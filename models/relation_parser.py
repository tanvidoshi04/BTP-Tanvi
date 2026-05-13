import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(n_in, n_hidden)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.linear(x))
        x = self.dropout(x)
        return x


class Biaffine(nn.Module):
    def __init__(self, n_in: int, n_out: int = 1, bias_x: bool = True, bias_y: bool = True):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.bias_x = bias_x
        self.bias_y = bias_y
        self.weight = nn.Parameter(torch.empty(n_out, n_in + int(bias_x), n_in + int(bias_y)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.bias_x:
            x = torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)
        if self.bias_y:
            y = torch.cat((y, torch.ones_like(y[..., :1])), dim=-1)

        # (B, O, S, S)
        s = torch.einsum("bxi,oij,byj->boxy", x, self.weight, y)
        if self.n_out == 1:
            s = s.squeeze(1)
        return s


class RelationBiaffineHead(nn.Module):
    """
    Predicts:
      - arc logits: (B, S, S)
      - relation logits: (B, S, S, R)
    where S is padded span count and R is number of relation classes.
    """

    def __init__(self, hidden_size: int, dim_biaffine: int, rel_num_classes: int, mlp_dropout: float = 0.0):
        super().__init__()
        self.rel_num_classes = rel_num_classes

        self.arc_mlp_h = MLP(n_in=hidden_size, n_hidden=dim_biaffine, dropout=mlp_dropout)
        self.arc_mlp_d = MLP(n_in=hidden_size, n_hidden=dim_biaffine, dropout=mlp_dropout)
        self.arc_biaff = Biaffine(n_in=dim_biaffine, n_out=1, bias_x=True, bias_y=True)

        self.rel_mlp_h = MLP(n_in=hidden_size, n_hidden=dim_biaffine, dropout=mlp_dropout)
        self.rel_mlp_d = MLP(n_in=hidden_size, n_hidden=dim_biaffine, dropout=mlp_dropout)
        self.rel_biaff = Biaffine(n_in=dim_biaffine, n_out=rel_num_classes, bias_x=True, bias_y=True)

    def forward(self, span_reprs: torch.Tensor) -> tuple:
        h_arc = self.arc_mlp_h(span_reprs)
        d_arc = self.arc_mlp_d(span_reprs)
        arc_logits = self.arc_biaff(h_arc, d_arc)  # (B, S, S)

        h_rel = self.rel_mlp_h(span_reprs)
        d_rel = self.rel_mlp_d(span_reprs)
        rel_logits = self.rel_biaff(h_rel, d_rel)  # (B, R, S, S)
        rel_logits = rel_logits.permute(0, 2, 3, 1).contiguous()  # (B, S, S, R)

        return arc_logits, rel_logits

    @staticmethod
    def compute_loss(
        arc_logits: torch.Tensor,
        rel_logits: torch.Tensor,
        arc_target: torch.Tensor,
        rel_target: torch.Tensor,
        pair_mask: torch.Tensor,
        rel_mask: torch.Tensor,
        lambda_arc: float = 1.0,
        lambda_rel: float = 1.0,
        rel_class_weights: torch.Tensor = None,
    ) -> dict:
        """
        pair_mask controls arc loss positions.
        rel_mask controls relation CE positions (typically gold-arc-only).
        """
        loss_dict = {}

        if pair_mask.any():
            arc_loss = F.binary_cross_entropy_with_logits(
                input=arc_logits[pair_mask],
                target=arc_target[pair_mask].float(),
                reduction="mean",
            )
        else:
            arc_loss = arc_logits.sum() * 0.0

        if rel_mask.any():
            rel_input = rel_logits[rel_mask]
            rel_tgt = rel_target[rel_mask]
            ce_kwargs = {
                "input": rel_input,
                "target": rel_tgt,
                "reduction": "mean",
            }
            if rel_class_weights is not None:
                ce_kwargs["weight"] = rel_class_weights
            rel_loss = F.cross_entropy(
                **ce_kwargs,
            )
        else:
            rel_loss = rel_logits.sum() * 0.0

        total_loss = lambda_arc * arc_loss + lambda_rel * rel_loss

        loss_dict["arc_loss"] = arc_loss
        loss_dict["rel_loss"] = rel_loss
        loss_dict["biaffine_loss"] = total_loss
        return loss_dict
