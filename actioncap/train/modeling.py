"""Qwen3-VL loading, LoRA attachment, and the action-log auxiliary head.

Heavy imports (transformers, peft) are deferred into the functions that need
them so this module can be imported and unit-tested in an environment where
only torch is present.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from .config import TrainConfig

#: Width of MotionDescriptor.to_targets().
AUX_TARGET_DIM = 9


class KinematicsHead(nn.Module):
    """Regresses continuous action-log quantities from pooled hidden states.

    This is action-log supervision without any text in the middle: translation,
    direction, rotation magnitude and gripper aperture come straight off the
    robot, and the model is penalised directly for getting them wrong. The
    language loss teaches it to *say* the motion; this teaches it to *represent*
    the motion, and gives a signal that no caption-metric can wash out.

    Deliberately small. It is a regression head on top of the trunk, and a wide
    head here would just be a second, worse decoder.
    """

    def __init__(self, hidden_size: int, out_dim: int = AUX_TARGET_DIM,
                 dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, out_dim),
        )

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool over unmasked positions, then project.

        Args:
            hidden: (B, T, H) last hidden states.
            mask: (B, T) 1 for real tokens.
        """
        m = mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
        # Match the head's own dtype rather than forcing fp32, so the module
        # stays uniform for FSDP.
        return self.net(pooled.to(next(self.net.parameters()).dtype))


class ViewProjector(nn.Module):
    """Projects the pooled VIDEO tokens to the space the consistency loss lives in.

    Small on purpose. It exists so the contrastive objective has somewhere to put
    view-invariant motion without dragging the trunk's representation around by
    the whole hidden dimension.
    """

    def __init__(self, hidden_size: int, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        z = self.net(pooled.to(next(self.net.parameters()).dtype))
        return nn.functional.normalize(z.float(), dim=-1)


def _gather_views(z: torch.Tensor, groups: torch.Tensor):
    """Every rank's projections and group ids, for negatives across ranks.

    A device batch of 3 windows with 3 cameras is ONE group and therefore has
    no negative at all. That is the collapse case the batch-size guard exists to
    catch. The fix is not a bigger device batch but letting each rank see the
    others, since the negatives are in the global batch on other devices.

    Other ranks' rows come in DETACHED. Each rank keeps the gradient for its own
    rows, both as anchors and as columns, and DDP sums those contributions when
    it reduces. Gathering with grad instead would ask autograd to reduce through
    the gather as well as through DDP, which is a second all-reduce for a term
    that is already accounted for.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return z, groups
    world = dist.get_world_size()
    if world < 2:
        return z, groups
    rank = dist.get_rank()
    zs = [torch.zeros_like(z) for _ in range(world)]
    gs = [torch.zeros_like(groups) for _ in range(world)]
    dist.all_gather(zs, z.detach().contiguous())
    dist.all_gather(gs, groups.contiguous())
    zs[rank] = z                      # keep the local rows differentiable
    return torch.cat(zs, 0), torch.cat(gs, 0)


def view_contrastive_loss(z: torch.Tensor, groups: torch.Tensor,
                          temperature: float = 0.07,
                          gather: bool = False) -> torch.Tensor:
    """InfoNCE over views, where a group is one window seen from every camera.

    **Agreement alone is degenerate.** A model that ignores the video is
    perfectly consistent across views, because a constant output agrees with
    itself, so a pure agreement term is satisfied by exactly the failure this is
    meant to fix. The negatives are therefore not optional: other windows in the
    batch have to be pushed away at the same time, which a constant cannot do.

    Returns a zero that still carries grad when the batch holds no positive pair,
    so a partial batch at the end of an epoch does not break the step.
    """
    n_local = len(groups)
    if gather:
        z_all, groups = _gather_views(z, groups)
    else:
        z_all = z
    n_all = len(groups)

    same = groups[:, None] == groups[None, :]
    eye = torch.eye(n_all, dtype=torch.bool, device=z.device)
    pos = same & ~eye
    # Anchors are this rank's rows only. Every rank scores its own rows against
    # the whole global batch, so each pair is counted once per rank that owns an anchor
    # in it, never twice.
    off = dist.get_rank() * n_local if gather and n_all != n_local else 0
    mine = torch.zeros(n_all, dtype=torch.bool, device=z.device)
    mine[off: off + n_local] = True
    if not (pos & mine[:, None]).any():
        return (z.sum() * 0.0)

    logits = (z_all @ z_all.t()) / temperature
    logits = logits.masked_fill(eye, float("-inf"))
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    # Select with a mask, never multiply by one. The diagonal of `logp` is -inf
    # after the self-similarity is removed, and -inf * False is NaN rather than
    # zero, which silently poisons the whole loss.
    logp = logp.masked_fill(~pos, 0.0)
    n_pos = pos.sum(1)
    keep = (n_pos > 0) & mine
    per = logp.sum(1)[keep] / n_pos[keep]
    return -per.mean()


def view_kl_loss(logits: torch.Tensor, labels: torch.Tensor,
                 groups: torch.Tensor,
                 row_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-view consistency in the space where it actually means something.

    The cameras of one window should predict the SAME next token, rather than
    merely have similar pooled embeddings.

    Generalised Jensen-Shannon over the views: take each view's next-token
    distribution at the supervised positions, average them, and penalise each
    view's divergence from that average. Zero when the three agree exactly,
    ln(3) when they are maximally spread, and unlike a pairwise KL it does not
    pick one view as the reference.

    **This is the loss whose trivial solution SelfEQ warns about, and
    cross-entropy is NOT a sufficient regulariser.** On a toy where one line
    switches whether the caption positions can see the clip:

        caption positions see the clip = True    lm_loss 4.2250  view_kl 0.270033
        caption positions see the clip = False   lm_loss 3.7782  view_kl 0.000000

    A model that ignores the video scores a PERFECT ZERO here, because three
    views it never looked at agree trivially. Cross-entropy does not stop that,
    since a caption is largely predictable from the language prior.

    So this term must never be run alone. Pair it with something that makes
    ignoring the video costly: `--pair-weight` swaps the clip under a fixed
    caption, `--view-temporal-negatives` shuffles the frames. The trainer
    refuses the unpaired configuration rather than report a trivial zero.

    It also needs no cross-rank gather. A device batch holding one whole group is
    enough, which is what a batch of 3 with 3 cameras is, so the ln(2) collapse
    case that forced `--view-gather` does not arise here at all.

    The three views tokenise identically, same prompt, same caption, same 480
    video placeholders, so this is a comparison at matching indices with nothing
    to align. Verified rather than assumed: `input_ids` are equal across views.

    `row_weight` carries the same per-camera weights the caption loss uses, and
    for the same reason: DROID's two exterior cameras are two third-person views
    of one scene and largely agree, so an unweighted average hands them two
    thirds of the vote and the reference the other views are pulled towards is
    mostly just the exteriors agreeing with each other. This is Lin's weighted
    generalised Jensen-Shannon: the mean becomes a weighted mean, each view's
    divergence from it is weighted the same way, and the ceiling becomes the
    entropy of the weights rather than ln(n). Equal weights reproduce the
    unweighted number exactly.
    """
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100

    losses = []
    for g in torch.unique(groups):
        idx = (groups == g).nonzero(as_tuple=True)[0]
        if len(idx) < 2:
            continue
        # Positions supervised in EVERY view of the group. They agree by
        # construction, but a truncated row would otherwise compare a caption
        # position against padding.
        common = mask[idx].all(0)
        if not bool(common.any()):
            continue
        logp = shift_logits[idx][:, common].float().log_softmax(-1)
        p = logp.exp()
        if row_weight is None:
            w = torch.full((len(idx),), 1.0 / len(idx), device=p.device,
                           dtype=p.dtype)
        else:
            w = row_weight.to(p.device).to(p.dtype)[idx]
            w = w / w.sum().clamp(min=1e-9)
        wv = w.view(-1, 1, 1)
        # clamp before the log, not after: a zero in the mean gives -inf and the
        # whole term becomes NaN with no other symptom.
        log_m = (p * wv).sum(0, keepdim=True).clamp_min(1e-9).log()
        losses.append(((p * (logp - log_m)).sum(-1) * w.view(-1, 1)).sum(0).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def pair_contrastive_loss(z_v: torch.Tensor, z_t: torch.Tensor,
                          groups: torch.Tensor, temperature: float = 0.07,
                          gather: bool = False) -> torch.Tensor:
    """InfoNCE between pooled video and pooled caption, both directions.

    Holds the caption and swaps the clip, which is the thing a collapsed model
    cannot survive. A model answering from a language prior rather than from
    the pixels scores every clip the same against a given caption, so it cannot
    put the right one first.

    **Views of one window are positives, not negatives.** Three cameras share one
    caption, so scoring row i's caption against row j's video where i and j are
    the same window would punish the model for being right. `groups` is the same
    tensor the cross-view terms use and carries exactly that.

    Symmetric: caption-finds-video and video-finds-caption. Asymmetric InfoNCE
    lets the two towers drift, because only one of them is ever the query.
    """
    if gather:
        z_v_all, g_all = _gather_views(z_v, groups)
        z_t_all, _ = _gather_views(z_t, groups)
        n_local, off = len(groups), (dist.get_rank() * len(groups)
                                     if dist.is_initialized() else 0)
    else:
        z_v_all, z_t_all, g_all = z_v, z_t, groups
        n_local, off = len(groups), 0

    n_all = len(g_all)
    pos = g_all[:, None] == g_all[None, :]
    mine = torch.zeros(n_all, dtype=torch.bool, device=z_v.device)
    mine[off: off + n_local] = True
    # Every row has at least its own pair, so unlike the cross-view term there
    # is no empty case,
    # but a batch of one group has no negative at all and the loss is then
    # minimised by anything. Refuse it rather than report a floor as a result.
    if n_all < 2 or bool(pos.all()):
        return (z_v.sum() + z_t.sum()) * 0.0

    def _side(q, k):
        logits = (q @ k.t()) / temperature
        logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logp = logp.masked_fill(~pos, 0.0)
        n_pos = pos.sum(1)
        keep = (n_pos > 0) & mine
        return -(logp.sum(1)[keep] / n_pos[keep]).mean()

    return 0.5 * (_side(z_t_all, z_v_all) + _side(z_v_all, z_t_all))


def row_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean log-probability per token of each row's supervised span.

    Averaged rather than summed. A corrupted caption is within a word or two of
    the true one in length, but not exactly, and a summed score would let the
    model win the ranking by preferring whichever is shorter.
    """
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe = shift_labels.masked_fill(~mask, 0)
    nll = nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        safe.reshape(-1), reduction="none").view(shift_labels.shape)
    nll = nll.masked_fill(~mask, 0.0)
    return -nll.sum(1) / mask.sum(1).clamp(min=1)


def weighted_lm_loss(logits: torch.Tensor, labels: torch.Tensor,
                     row_weight: torch.Tensor | None = None,
                     keep: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy with a per-row weight, and a per-row on/off switch.

    We are not SelfEQ. SelfEQ has no ground truth and has to make two
    explanations agree with each other; we have the caption, so every view can
    simply be trained against it. What is left to choose is how much each view
    counts, and the default of "equally" is a choice nobody made deliberately.

    DROID gives two exterior cameras and one on the gripper. The exteriors are
    two third-person views of the same scene and largely say the same thing, so
    at equal weight they outvote the wrist two to one on every window. The wrist
    is the view that can actually see which part is gripped and how, and it is
    the one that resembles FastUMI, which is a fisheye bolted to a handheld
    gripper and is where transfer is measured.

    Weighting is per TOKEN, not per row, so this reduces exactly to the standard
    loss when every weight is 1. A per-row mean would also change how windows of
    different caption length trade off against each other, which is a second
    change nobody asked for.

    `keep` drops rows entirely, which is what the near-miss rows need: the
    model must never be trained to produce them.
    """
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    if keep is not None:
        mask = mask & keep.to(mask.device).unsqueeze(1)
    safe = shift_labels.masked_fill(~mask, 0)
    nll = nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        safe.reshape(-1), reduction="none").view(shift_labels.shape)
    w = mask.to(nll.dtype)
    if row_weight is not None:
        w = w * row_weight.to(nll.device).to(nll.dtype).unsqueeze(1)
    return (nll * w).sum() / w.sum().clamp(min=1e-6)


def caption_ranking_loss(lp: torch.Tensor, neg_of: torch.Tensor,
                         margin: float = 0.05,
                         weights: torch.Tensor | None = None) -> torch.Tensor:
    """The true caption must beat its near-miss by `margin`, per token.

    A hinge rather than a log-ratio. Once the true caption is clearly ahead the
    pair stops contributing, which is what keeps the term from spending the rest
    of training pushing an already-won margin wider and distorting the language
    model that has to generate.
    """
    idx = (neg_of >= 0).nonzero(as_tuple=True)[0]
    if not len(idx):
        return lp.sum() * 0.0
    pos = lp[neg_of[idx]]
    hinge = torch.clamp(margin - (pos - lp[idx]), min=0.0)
    if weights is None:
        return hinge.mean()
    # Weighted MEAN, not a weighted sum. A sum would make the term's size depend
    # on which facts happened to be drawn this step, and the total loss would
    # then wobble for a reason that has nothing to do with learning.
    w = weights.to(hinge.dtype)
    return (hinge * w).sum() / w.sum().clamp(min=1e-6)


class MotionCaptioner(nn.Module):
    """Qwen3-VL plus an optional kinematics head, with a combined loss.

    Without the head this is a thin passthrough, so the same training script
    covers plain caption fine-tuning and log-supervised fine-tuning.
    """

    def __init__(self, base, aux_weight: float = 0.0, hidden_size: int | None = None,
                 dtype: torch.dtype | None = None,
                 view_weight: float = 0.0, view_temperature: float = 0.07,
                 video_token_id: int | None = None, view_gather: bool = False,
                 pair_weight: float = 0.0, pair_temperature: float = 0.07,
                 view_kl_weight: float = 0.0,
                 neg_weight: float = 0.0, neg_margin: float = 0.05,
                 neg_kind_weights: dict[str, float] | None = None):
        super().__init__()
        self.base = base
        self.aux_weight = float(aux_weight)
        self.view_weight = float(view_weight)
        self.view_temperature = float(view_temperature)
        self.view_gather = bool(view_gather)
        self.view_kl_weight = float(view_kl_weight)
        self.pair_weight = float(pair_weight)
        self.pair_temperature = float(pair_temperature)
        self.neg_weight = float(neg_weight)
        self.neg_margin = float(neg_margin)
        # register_buffer refuses a name the module already has, so the None
        # case is an assignment and the tensor case is a buffer, never both.
        if neg_kind_weights:
            from ..teacher.corrupt import KINDS
            self.register_buffer("neg_kind_weights", torch.tensor(
                [float(neg_kind_weights.get(k, 1.0)) for k in KINDS]),
                persistent=False)
        else:
            self.neg_kind_weights = None
        self.video_token_id = video_token_id
        self.view_proj: ViewProjector | None = None
        #: The caption-clip term needs its own pair of towers. Reusing `view_proj` for the video
        #: side would make one projector serve two objectives that pull it in
        #: different directions, and neither term's number would then mean what
        #: it says.
        self.pair_v_proj: ViewProjector | None = None
        self.pair_t_proj: ViewProjector | None = None
        if self.view_weight > 0 or self.pair_weight > 0:
            if hidden_size is None:
                hidden_size = _hidden_size(base)
        if self.view_weight > 0:
            self.view_proj = ViewProjector(hidden_size)
            if dtype is not None:
                self.view_proj.to(dtype)
        if self.pair_weight > 0:
            self.pair_v_proj = ViewProjector(hidden_size)
            self.pair_t_proj = ViewProjector(hidden_size)
            if dtype is not None:
                self.pair_v_proj.to(dtype)
                self.pair_t_proj.to(dtype)
        #: Last step's loss breakdown. Kept on the MODULE, not on the output.
        #: Under mixed precision accelerate rebuilds the ModelOutput from its
        #: registered keys, so any extra attribute set on it is silently
        #: discarded, and the loss terms would never reach the log.
        self.last_loss_parts: dict[str, float] = {}
        self.aux_head: KinematicsHead | None = None
        if self.aux_weight > 0:
            if hidden_size is None:
                hidden_size = _hidden_size(base)
            self.aux_head = KinematicsHead(hidden_size)
            if dtype is not None:
                # FSDP asserts a single original parameter dtype across the
                # module. A fp32 head on a bf16 trunk trips it before the first
                # step, with an error that names the dtypes but not the module.
                self.aux_head.to(dtype)

    @property
    def config(self):
        return self.base.config

    def gradient_checkpointing_enable(self, **kw):
        if hasattr(self.base, "gradient_checkpointing_enable"):
            self.base.gradient_checkpointing_enable(**kw)

    def _video_mask(self, inputs, hidden):
        """1 on the video tokens only.

        Pooling over every token would include the target caption, which is the
        SAME string for all three views of a window. The consistency loss would
        then be satisfied by the text alone and would teach nothing about the
        pixels, which is the one thing it exists to do.
        """
        ids = inputs.get("input_ids")
        if ids is None or self.video_token_id is None:
            return None
        m = (ids == self.video_token_id)
        return m if m.any() else None

    def _text_mask(self, labels, hidden):
        """1 on the supervised caption tokens only.

        The text tower must read the CAPTION, not the prompt. The prompt is the
        same string on every row, so pooling it would make every text embedding
        near-identical and the caption-clip term would be satisfied by matching
        nothing.
        """
        if labels is None:
            return None
        m = labels != -100
        return m if m.any() else None

    def forward(self, aux_targets: torch.Tensor | None = None,
                view_groups: torch.Tensor | None = None,
                neg_of: torch.Tensor | None = None,
                neg_kind: torch.Tensor | None = None,
                row_weight: torch.Tensor | None = None, **inputs):
        want_aux = self.aux_head is not None and aux_targets is not None
        want_view = (self.view_proj is not None and view_groups is not None
                     and (self.view_gather
                          or len(torch.unique(view_groups)) < len(view_groups)))
        want_pair = (self.pair_v_proj is not None and view_groups is not None)
        want_neg = (self.neg_weight > 0 and neg_of is not None
                    and bool((neg_of >= 0).any()))
        want_kl = (self.view_kl_weight > 0 and view_groups is not None)

        labels = inputs.get("labels")
        # The base model's own loss cannot drop a row or weight one, so any run
        # that needs either computes it here instead.
        manual_lm = want_neg or row_weight is not None
        if manual_lm:
            inputs = {k: v for k, v in inputs.items() if k != "labels"}
        out = self.base(**inputs, output_hidden_states=want_aux or want_view
                        or want_pair)

        if want_neg:
            lp = row_logprobs(out.logits, labels)
        if manual_lm:
            keep = (neg_of < 0) if want_neg else None
            out.loss = weighted_lm_loss(out.logits, labels, row_weight, keep)
        if not (want_aux or want_view or want_pair or want_neg or want_kl):
            return out

        # The ranking term needs no hidden states, so a run with only the ranking term must
        # not reach for them. They are not there and the error names a tuple
        # index rather than the option that was never asked for.
        hidden = out.hidden_states[-1] if (want_aux or want_view or want_pair) \
            else None
        mask = inputs.get("attention_mask")
        if mask is None and hidden is not None:
            mask = torch.ones(hidden.shape[:2], device=hidden.device)

        total = out.loss
        parts = {"lm_loss": float(out.loss.detach())}
        out.lm_loss = out.loss.detach()
        if want_aux:
            pred = self.aux_head(hidden, mask)
            aux_loss = nn.functional.mse_loss(pred, aux_targets.to(pred.dtype))
            total = total + self.aux_weight * aux_loss
            out.aux_loss = aux_loss.detach()
            parts["aux_loss"] = float(aux_loss.detach())
        vm = (self._video_mask(inputs, hidden)
              if (want_view or want_pair) else None)

        # A negative row carries the SAME video as the row it corrupts, under a
        # wrong caption. Feeding it to the contrastive terms would offer the
        # cross-view term a duplicate video as a positive and would tell the
        # caption-clip term that a wrong caption matches this clip. So the
        # contrastive terms see the real rows only.
        real = (neg_of < 0) if want_neg else None
        groups_c = view_groups
        if real is not None and view_groups is not None:
            groups_c = view_groups.to(real.device)[real]

        def _pool(m):
            w = m.to(hidden.dtype).unsqueeze(-1)
            z = (hidden * w).sum(1) / w.sum(1).clamp(min=1.0)
            return z[real.to(z.device)] if real is not None else z

        if want_view and vm is not None:
            z = self.view_proj(_pool(vm))
            view_loss = view_contrastive_loss(z, groups_c.to(z.device),
                                              self.view_temperature,
                                              gather=self.view_gather)
            total = total + self.view_weight * view_loss
            out.view_loss = view_loss.detach()
            parts["view_loss"] = float(view_loss.detach())
        if want_pair and vm is not None:
            tm = self._text_mask(labels, hidden)
            if tm is not None:
                zv = self.pair_v_proj(_pool(vm))
                zt = self.pair_t_proj(_pool(tm))
                pair_loss = pair_contrastive_loss(
                    zv, zt, groups_c.to(zv.device), self.pair_temperature,
                    gather=self.view_gather)
                total = total + self.pair_weight * pair_loss
                out.pair_loss = pair_loss.detach()
                parts["pair_loss"] = float(pair_loss.detach())
        if want_kl:
            # Only the real rows. A near-miss row carries a different caption and
            # a shuffled row carries none, so neither is a view of anything.
            keep = (neg_of < 0) if want_neg else None
            lg = out.logits if keep is None else out.logits[keep.to(out.logits.device)]
            lb = labels if keep is None else labels[keep.to(labels.device)]
            gk = (view_groups if keep is None
                  else view_groups.to(keep.device)[keep])
            rw = None
            if row_weight is not None:
                rw = (row_weight if keep is None
                      else row_weight.to(keep.device)[keep])
            kl = view_kl_loss(lg, lb.to(lg.device), gk.to(lg.device), rw)
            total = total + self.view_kl_weight * kl
            out.view_kl = kl.detach()
            parts["view_kl"] = float(kl.detach())
        if want_neg:
            w = None
            if neg_kind is not None and self.neg_kind_weights is not None:
                k = neg_kind.to(lp.device)[neg_of.to(lp.device) >= 0]
                w = self.neg_kind_weights.to(lp.device)[k.clamp(min=0)]
            neg_loss = caption_ranking_loss(lp, neg_of.to(lp.device),
                                            self.neg_margin, weights=w)
            total = total + self.neg_weight * neg_loss
            out.neg_loss = neg_loss.detach()
            parts["neg_loss"] = float(neg_loss.detach())
            # How often the true caption is already ahead. The loss falls as the
            # margin is won and so does this, and the two falling together is
            # what distinguishes learning from the term switching itself off.
            with torch.no_grad():
                idx = (neg_of >= 0).nonzero(as_tuple=True)[0]
                if len(idx):
                    won = (lp[neg_of[idx]] > lp[idx]).float()
                    parts["neg_ahead"] = float(won.mean())
                    # Per corrupted fact, because a mixture of easy and hard
                    # negatives saturates one at a time and the aggregate hides
                    # it.
                    if neg_kind is not None:
                        from ..teacher.corrupt import KINDS
                        ks = neg_kind.to(lp.device)[idx]
                        for k in ks.unique().tolist():
                            if 0 <= k < len(KINDS):
                                m = ks == k
                                parts[f"ahead.{KINDS[k]}"] = float(won[m].mean())
        out.loss = total
        self.last_loss_parts = parts
        return out

    def generate(self, *args, **kwargs):
        return self.base.generate(*args, **kwargs)

    def save_pretrained(self, path, **kw):
        self.base.save_pretrained(path, **kw)
        if self.aux_head is not None:
            torch.save(self.aux_head.state_dict(), f"{path}/kinematics_head.pt")
        if self.view_proj is not None:
            torch.save(self.view_proj.state_dict(), f"{path}/view_projector.pt")
        if self.pair_v_proj is not None:
            torch.save({"video": self.pair_v_proj.state_dict(),
                        "text": self.pair_t_proj.state_dict()},
                       f"{path}/pair_projectors.pt")


def _hidden_size(model) -> int:
    cfg = model.config
    for attr in ("hidden_size", "text_config", "llm_config"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int):
            return val
        if val is not None and hasattr(val, "hidden_size"):
            return val.hidden_size
    raise AttributeError(
        "could not infer hidden_size from the model config; pass hidden_size= explicitly"
    )


def resolve_model_class(model_id: str | None = None):
    """First available multimodal generation class in this transformers version.

    Written as an explicit loop because getattr(mod, name, default) evaluates
    the default EAGERLY: naming a fallback class that a newer transformers has
    removed raises AttributeError even when the preferred class exists.
    transformers 5.x dropped AutoModelForVision2Seq, which is exactly that trap.
    """
    import transformers

    # Dispatch by the checkpoint config whenever the auto class exists, with or
    # without a model id. Qwen3.5 is not Qwen3-VL, and naming Qwen3-VL first
    # would load a Qwen3.5 checkpoint into the wrong class. For
    # Qwen3-VL checkpoints the auto class resolves to the same class as before.
    if getattr(transformers, "AutoModelForImageTextToText", None) is not None:
        return transformers.AutoModelForImageTextToText

    for name in ("Qwen3VLForConditionalGeneration",
                 "AutoModelForVision2Seq",
                 "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise ImportError(
        "no multimodal generation class found in "
        f"transformers {transformers.__version__}")


def load_processor(cfg: TrainConfig):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None)
    if tok is not None and tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return proc


def load_model(cfg: TrainConfig):
    """Load Qwen3-VL, freeze what the config says to freeze, attach LoRA + head."""
    import transformers

    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    model_cls = resolve_model_class(cfg.model_id)
    base = model_cls.from_pretrained(
        cfg.model_id,
        dtype=dtype,
        attn_implementation=cfg.attn_implementation,
        trust_remote_code=True,
    )

    _set_tower_trainable(base, "visual", cfg.lora.train_vision_tower)
    _set_tower_trainable(base, "merger", cfg.lora.train_merger)

    if cfg.lora.enabled:
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model

        peft_cfg = PeftLoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=(
                [name for name, module in base.named_modules()
                 if isinstance(module, nn.Linear)
                 and ".language_model.layers." in name]
                if cfg.lora.target_modules == ("language_linears",)
                or cfg.lora.target_modules == ["language_linears"]
                else list(cfg.lora.target_modules)
            ),
            modules_to_save=list(cfg.lora.modules_to_save) or None,
            bias="none",
            task_type="CAUSAL_LM",
        )
        base = get_peft_model(base, peft_cfg)
        base.print_trainable_parameters()

    vid_tok = getattr(getattr(base, "config", None), "video_token_id", None)
    model = MotionCaptioner(base, aux_weight=cfg.aux_kinematics_weight, dtype=dtype,
                            view_weight=cfg.view_consistency_weight,
                            view_temperature=cfg.view_consistency_temperature,
                            video_token_id=vid_tok,
                            view_gather=cfg.view_consistency_gather,
                            pair_weight=cfg.pair_contrastive_weight,
                            pair_temperature=cfg.pair_contrastive_temperature,
                            view_kl_weight=cfg.view_kl_weight,
                            neg_weight=cfg.negative_caption_weight,
                            neg_margin=cfg.negative_caption_margin,
                            neg_kind_weights=cfg.negative_kind_weights)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
            "use_reentrant": cfg.gradient_checkpointing_use_reentrant})
    return model


def _set_tower_trainable(model, name: str, trainable: bool) -> None:
    """Freeze/unfreeze a submodule by attribute name, wherever it lives."""
    tower = getattr(model, name, None)
    if tower is None:
        inner = getattr(model, "model", None)
        tower = getattr(inner, name, None) if inner is not None else None
    if tower is None:
        return
    for p in tower.parameters():
        p.requires_grad = trainable


def trainable_parameter_summary(model: nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * train / max(total, 1)
    return f"trainable {train:,} / {total:,} params ({pct:.3f}%)"


def stop_at_turn_end(model, processor) -> list[int]:
    """Make generate() stop at the end of the assistant turn, <|im_end|>.

    Qwen3-VL ships a generation_config whose eos is [<|im_end|>, <|endoftext|>].
    Qwen3.5 ships none, and its text config names only <|endoftext|>. The base
    model happens to emit <|endoftext|> right after <|im_end|>, so it stops. A
    model fine-tuned on targets ending "<|im_end|>\n" writes the newline and
    keeps going until the token cap. Call this after loading, before any generate(). On Qwen3-VL it changes nothing.
    """
    tok = getattr(processor, "tokenizer", processor)
    want = []
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None):
            want.append(i)
    gc = model.generation_config
    have = gc.eos_token_id
    have = [] if have is None else ([have] if isinstance(have, int) else list(have))
    gc.eos_token_id = list(dict.fromkeys(have + want))
    if gc.pad_token_id is None and getattr(tok, "pad_token_id", None) is not None:
        gc.pad_token_id = tok.pad_token_id
    return gc.eos_token_id


def merge_adapter(model, run, scale: float = 1.0):
    """Load a LoRA run onto `model` and merge it, with its update scaled by `scale`.

    scale 1 is the fine-tuned model, 0 is the base model, and values between are
    a straight interpolation of the weights, since a merged LoRA adds
    B @ A * (alpha / r) to each weight and scaling B scales that update. Weight
    interpolation between a fine-tuned model and its base is known to recover
    robustness out of distribution while keeping much of the in-distribution
    gain (Wortsman et al., 2022, WiSE-FT). It costs no training to try.
    """
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(run))
    if scale != 1.0:
        import torch
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.mul_(scale)
    return model.merge_and_unload()
