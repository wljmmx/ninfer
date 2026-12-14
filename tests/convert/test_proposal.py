from __future__ import annotations

import numpy as np
import torch

from tools.convert.model import Model, Parameter
from tools.convert.proposal import add_proposal
from tools.convert.recipe import Recipe
from tools.convert.resources import token_domain
from tools.convert.sources.logical import array_source


def test_proposal_rows_ids_and_uses_follow_final_token_domain(tmp_path):
    head = torch.arange(8 * 4).reshape(8, 4).to(torch.bfloat16)
    count, special = token_domain(
        {
            "model": {"vocab": {str(i): i for i in range(5)}},
            "added_tokens": [{"id": 5, "content": "<eos>", "special": True}],
        },
        {"added_tokens_decoder": {}},
        vocab_size=8,
    )
    model = Model(
        {
            "text": {"config": {"vocab_size": 8}},
            "mtp": {"config": {}, "target": "text"},
        },
        token_count=count,
        special_token_ids=special,
    )
    model.add(Parameter("text/output_head", (8, 4), array_source(head, "head")))
    ranking = tmp_path / "ranking.i64"
    np.array([[9, 5, 9, 5, 0, 0, 999, 999], [999] * 8], dtype="<i8").tofile(ranking)
    recipe = Recipe(model)
    add_proposal(recipe, ranking=ranking, rows=3)
    ids = model.parameters["proposal/token_ids"].source.values()
    selected = model.parameters["proposal/head"].source.values().reshape(3, 4)
    assert ids.dtype == torch.int32 and ids.tolist() == [0, 2, 5]
    assert torch.equal(selected, head[[0, 2, 5]])
    assert model.parameters["proposal/head"].inputs == ("mtp/final_hidden",)
    assert model.components["text"]["proposal"] == {"domain": "indexed", "rows": 3}


def test_full_vocabulary_proposal_has_no_token_ids_and_uses_mse_a16():
    """Qwen4 proposal_domain=full: every row, no ranking, no token_ids, grouped_mse + A16Only."""
    from tools.convert.proposal import add_official_proposal

    head = torch.arange(4 * 64, dtype=torch.float32).reshape(4, 64).to(torch.bfloat16)
    model = Model(
        {
            "text": {"config": {"vocab_size": 4}},
            "mtp": {"config": {}, "target": "text"},
            "dflash2": {"config": {}, "target": "text"},
        },
        token_count=4,
        proposal_domain="full",
    )
    model.add(Parameter("text/output_head", (4, 64), array_source(head, "head")))
    recipe = Recipe(model)
    add_official_proposal(recipe, ranking="/nonexistent/ranking.i64", rows=2)
    assert "proposal/token_ids" not in model.parameters
    assert model.components["text"]["proposal"] == {"domain": "full"}
    selected = model.parameters["proposal/head"].source.values().reshape(4, 64)
    assert torch.equal(selected, head)
    assert model.parameters["proposal/head"].inputs == (
        "mtp/final_hidden",
        "dflash2/final_hidden",
    )
    assignment = recipe.selections["proposal/head"][0]
    assert assignment.format == "q4_g64_fp16"
    assert assignment.method is not None
    assert assignment.method.__name__ == "grouped_mse"
    assert recipe.policies[("proposal/head", "mtp/final_hidden")] == "A16Only"
    assert recipe.policies[("proposal/head", "dflash2/final_hidden")] == "A16Only"
