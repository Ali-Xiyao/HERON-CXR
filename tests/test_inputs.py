"""Check patient-pair grouping and historical report handling on synthetic inputs."""
import numpy as np
import torch

from data.study_pairs import StudyBatchSampler

def test_the_sampler_never_splits_a_pair():
    rng = np.random.default_rng(17)
    pair = np.repeat(np.arange(400), rng.integers(1, 7, 400))
    rng.shuffle(pair)
    for shuffle in (False, True):
        g = torch.Generator().manual_seed(17) if shuffle else None
        sampler = StudyBatchSampler(pair, 16, shuffle=shuffle, generator=g)
        batches = list(sampler)
        seen = np.concatenate([np.asarray(b) for b in batches])
        assert sorted(seen.tolist()) == list(range(len(pair))), \
            "the sampler dropped or duplicated a row"
        where = {}
        for i, b in enumerate(batches):
            for position in b:
                key = int(pair[position])
                assert where.setdefault(key, i) == i, \
                    f"pair {key} is split across batches"
        # ``len`` must describe the pass that FOLLOWS it and must not consume
        # the shuffle stream: 97 against 95 is how this was caught.
        assert len(sampler) == len(batches)
        again = list(sampler)
        assert len(sampler) == len(again)


def test_the_sampler_walks_the_split_in_order_when_unshuffled():
    """An evaluation pass must be deterministic and in cohort order.

    Not for correctness of the join -- the dump carries ``row`` -- but so that
    two passes over the same split produce the same batches, which is what
    makes a coupled row reproducible at all.
    """
    pair = np.array([0, 0, 1, 2, 2, 2, 3])
    a = list(StudyBatchSampler(pair, 3, shuffle=False, generator=None))
    b = list(StudyBatchSampler(pair, 3, shuffle=False, generator=None))
    assert a == b
    # pair 0 is two rows and pair 1 is one, so a target of 3 packs both
    assert a[0] == [0, 1, 2]
    assert [p for batch in a for p in batch] == list(range(len(pair)))


def test_report_lookup_uses_only_the_prior_study(tmp_path):
    from data.reports import read_prior_sentences, report_path

    row = {"patient_id": "11", "prior_study_id": 1, "current_study_id": 2}
    for study, body in [(1, "Historical sentence."), (2, "Later sentence.")]:
        path = report_path(tmp_path, row["patient_id"], study)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("INDICATION: Administrative text.\nFINDINGS: " + body)
    assert read_prior_sentences(tmp_path, row) == ["Historical sentence."]
    assert read_prior_sentences(tmp_path, {**row, "prior_study_id": None}) == []


def test_missing_reports_have_no_valid_sentence_positions():
    from data.reports import collate_sentences

    empty = np.empty((0, 512), dtype=np.float16)
    values = np.full((2, 512), 3, dtype=np.float16)
    padded, mask = collate_sentences([empty, values])
    assert padded.shape == (2, 2, 512)
    assert mask.tolist() == [[False, False], [True, True]]
    assert padded[1].eq(3).all()


def test_empty_split_yields_no_batches():
    sampler = StudyBatchSampler(np.array([], dtype=int), 16, shuffle=False, generator=None)
    assert list(sampler) == []
    assert len(sampler) == 0


def test_text_embeddings_preserve_prompts_and_sentence_order():
    from encoders.text import encode_findings, encode_sentences

    seen = []

    def tokenizer(strings):
        seen.extend(strings)
        return torch.tensor([len(item) for item in strings])[:, None]

    class Tower:
        def encode_text(self, ids):
            return ids.expand(-1, 512)

    embeddings = encode_findings(Tower(), tokenizer, ["Pneumonia"])
    assert seen == ["chest x-ray finding: Pneumonia"]
    assert embeddings.shape == (1, 512)
    lines = ["One.", "Second.", "Third."]
    blocks = encode_sentences(Tower(), tokenizer, lines, batch_size=2)
    assert blocks[:, 0].tolist() == [4, 7, 6]
    assert blocks.dtype == torch.float16 and seen[1:] == lines
    assert encode_sentences(Tower(), tokenizer, []).shape == (0, 512)
