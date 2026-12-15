import numpy as np

from openpi.models import tokenizer as _tokenizer


def test_tokenize():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=10)
    tokens, masks = tokenizer.tokenize("Hello, world!")

    assert tokens.shape == (10,)
    assert masks.shape == (10,)


def test_fast_tokenizer():
    prompt = "Hello, world!"
    state = np.random.rand(5).astype(np.float32)
    action = np.random.rand(3, 2).astype(np.float32)
    tokenizer = _tokenizer.FASTTokenizer(max_len=256)
    tokens, token_masks, ar_masks, loss_masks = tokenizer.tokenize(prompt, state, action)

    assert tokens.shape == (256,)
    assert token_masks.shape == (256,)
    assert ar_masks.shape == (256,)
    assert loss_masks.shape == (256,)

    act = tokenizer.extract_actions(tokens, 3, 2)
    assert act.shape == (3, 2)


def test_tokenize_drop_state_keeps_the_pi05_format_without_the_state():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=64)
    state = np.zeros(7)
    with_state, _ = tokenizer.tokenize("pick toy", state)
    without, mask = tokenizer.tokenize("pick toy", state, drop_state=True)
    sentencepiece = tokenizer._tokenizer  # noqa: SLF001
    assert (
        sentencepiece.decode([int(t) for t, m in zip(without, mask, strict=True) if m]) == "Task: pick toy;\nAction: "
    )
    assert "State: 128 128" in sentencepiece.decode([int(t) for t in with_state])


def test_a_no_loss_span_is_seen_as_the_unmarked_text_but_not_trained_on():
    tokenizer = _tokenizer.KITargetTokenizer(max_len=32)
    sentencepiece = tokenizer._tokenizer  # noqa: SLF001
    box = "<loc0001><loc0002><loc0003><loc0004>"
    tokens, mask, loss_mask = tokenizer.tokenize(f"Right: {box} Left:⟦ none⟧ Wrist: {box}", None)
    plain, plain_mask, _ = tokenizer.tokenize(f"Right: {box} Left: none Wrist: {box}", None)
    assert (tokens == plain).all()
    assert (mask == plain_mask).all()
    assert [sentencepiece.id_to_piece(int(t)) for t in tokens[mask & ~loss_mask]] == ["▁none"]
    assert loss_mask[int(mask.sum()) - 1]


def test_truncation_cuts_the_loss_mask_with_the_tokens():
    tokenizer = _tokenizer.KITargetTokenizer(max_len=3)
    tokens, mask, loss_mask = tokenizer.tokenize("Left:⟦ none⟧ Wrist:", None)
    sentencepiece = tokenizer._tokenizer  # noqa: SLF001
    assert [sentencepiece.id_to_piece(int(t)) for t in tokens] == ["Left", ":", "▁none"]
    assert mask.tolist() == [True, True, True]
    assert loss_mask.tolist() == [True, True, False]
