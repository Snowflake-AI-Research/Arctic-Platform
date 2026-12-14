from types import SimpleNamespace

from vllm.v1.outputs import DraftTokenIds

from arctic_platform.inference.vllm.patches import SchedulerPatch


def test_sync_scheduler_trims_generated_drafts():
    received = []
    requests = {"a": SimpleNamespace(_arctic_draft_length=2),
                "b": SimpleNamespace(_arctic_draft_length=0),
                "c": SimpleNamespace()}
    scheduler = SimpleNamespace(requests=requests, _orig_sync_update_draft_token_ids=received.append)
    drafts = DraftTokenIds(["a", "b", "c"], [[1, 2, -1], [-1, -1], [4, 5]])
    SchedulerPatch.update_draft_token_ids(scheduler, drafts)
    assert received[0].draft_token_ids == [[1, 2], [], [4, 5]]
    assert drafts.draft_token_ids == [[1, 2, -1], [-1, -1], [4, 5]]


def test_sync_scheduler_records_lengths_after_output():
    request = SimpleNamespace()
    scheduler = SimpleNamespace(requests={"a": request}, _orig_sync_update_from_output=lambda *args: "ok")
    output = SimpleNamespace(_arctic_draft_lengths={"a": 2, "finished": 3})
    assert SchedulerPatch.update_from_output(scheduler, None, output) == "ok"
    assert request._arctic_draft_length == 2
