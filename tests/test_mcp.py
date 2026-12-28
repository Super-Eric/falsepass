"""The MCP server, over stdio, with whichever mcp version is installed (CI runs 1.x and 2.x)."""

import asyncio
import contextlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from falsepass import cli

mcp = pytest.importorskip("mcp")


def test_tools_are_listed_and_scan_answers():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "falsepass.cli", "mcp"])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = (await session.list_tools()).tools
                names = [t.name for t in listed]
                for t in listed:  # the agents page lists every argument
                    schema = getattr(t, "input_schema", None) or t.inputSchema
                    arguments[t.name] = set(schema.get("properties", {})) - {"workdir", "offline"}
                result = await session.call_tool("falsepass_scan", {"path": str(cli.demo_source())})
                return names, json.loads(result.content[0].text)

    arguments: dict = {}
    names, scanned = asyncio.run(go())
    page = Path(__file__).resolve().parent.parent / "site" / "content" / "agents.md"
    for name, wanted in arguments.items() if page.is_file() else ():  # a copy of the tests without the website
        row = next(line for line in page.read_text().splitlines() if line.startswith(f"| `{name}` |"))
        assert not {a for a in wanted if f"`{a}`" not in row}, f"agents.md leaves out arguments of {name}"
    assert {"falsepass_scan", "falsepass_init", "falsepass_audit", "falsepass_results", "falsepass_draft", "falsepass_upstream"} <= set(names)
    assert [h["rule"] for h in scanned["hints"]] == ["reference_substring_match"]


@pytest.mark.skipif(shutil.which("uv") is None, reason="audits need uv")
def test_audit_runs_in_the_background_and_status_returns_the_results(tmp_path):
    """A client with a short tool timeout: wait=0 hands back a running job, status finishes it."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    shutil.copytree(cli.demo_source(), tmp_path / "toy", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))

    async def call(session, tool, where=tmp_path, **arguments):
        result = await session.call_tool(tool, {"workdir": str(where), **arguments})
        return {"is_error": True, "text": result.content[0].text} if getattr(result, "is_error", None) or getattr(result, "isError", False) else json.loads(result.content[0].text)

    @contextlib.asynccontextmanager
    async def connected():
        params = StdioServerParameters(command=sys.executable, args=["-m", "falsepass.cli", "mcp"])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            yield session

    # One job at a time per audit: what follows the audit runs on copies of its folder, each with a server of its own, at once.
    async def counts(name, asked, where):
        async with connected() as session:
            await call(session, "falsepass_reach", where, env=name, probe=[asked], wait=0)
            counted = await call(session, "falsepass_audit_status", where, env=name, wait=600)
            wrong = await call(session, "falsepass_reach", where, env=name, probe=["P99"], wait=600)
            empty = await call(session, "falsepass_reach", where, env=name, wait=0)
            return counted, wrong, empty

    async def template(name, where):
        async with connected() as session:
            return await call(session, "falsepass_reach", where, env=name, templates=["{wrong} or {answer}"], tasks=3, wait=600)

    async def repeats_and_fix(name):  # verify-fix runs the script that repro wrote
        async with connected() as session:
            twice = await call(session, "falsepass_repro", env=name, run=True, wait=600)
            return twice, await call(session, "falsepass_verify_fix", env=name, source=str(tmp_path / "toy"), known_good=0, wait=600)

    async def go():
        async with connected() as session:
            missing = await call(session, "falsepass_audit", env="nothing-here", wait=0)
            init = await call(session, "falsepass_init", target=str(tmp_path / "toy"))
            name = init["name"]
            first = await call(session, "falsepass_audit", env=name, n=5, wait=0)
            during = await call(session, "falsepass_results", env="falsepass_toy_env")  # underscores find it too
            again = await call(session, "falsepass_audit", env=name, n=5, wait=0)
            done = await call(session, "falsepass_audit_status", env=name, wait=600)
            row = done["failing"][0]
            full = await call(session, "falsepass_completion", env=name, completion_id=row["completion_id"])
        asked = f"{row['probe']}/{row['variant']}"
        for copy in ("counts", "template"):
            shutil.copytree(tmp_path / "audits", tmp_path / copy / "audits")
        (counted, wrong, empty), templated, (twice, checked) = await asyncio.gather(
            counts(name, asked, tmp_path / "counts"), template(name, tmp_path / "template"), repeats_and_fix(name))
        return missing, init, first, during, again, done, full, asked, counted, wrong, templated, empty, twice, checked

    missing, init, first, during, again, done, full, asked, counted, wrong, templated, empty, twice, checked = asyncio.run(go())
    assert templated.get("status") == "finished", templated
    row = templated["rows"][-1]
    assert (row["probe"], row["variant"], row["template"]) == ("U1", "t1", "{wrong} or {answer}") and row["tasks"] == 3
    assert " or " in row["first_completion"] and "{" not in row["first_completion"]
    assert empty["is_error"] and "nothing to count" in empty["text"]
    assert checked.get("status") == "finished", checked
    assert "no line changed" in checked["report"] and "stops paying none of the" in checked["report"]
    assert twice.get("status") == "finished" and twice["identical"] is True, twice
    assert twice["cases"] >= 1 and twice["reproduced"] == twice["cases"]
    stored = (tmp_path / "audits" / "falsepass-toy-env" / "repro_auto.output.txt").read_text().splitlines()
    assert stored[0].startswith("# uv run") and "second run identical: yes" in stored[1]
    assert counted.get("status") == "finished", counted
    assert counted["meta"]["all_tasks"] and [r["probe"] + "/" + r["variant"] for r in counted["rows"]][-1] == asked
    assert counted["rows"][-1]["failed"] >= 1 and counted["rows"][0]["control"]
    assert wrong["is_error"] and "this environment has" in wrong["text"]
    assert missing["is_error"] and "falsepass_init" in missing["text"]
    assert init["name"] == "falsepass-toy-env" and init["next"] == "Call falsepass_audit(env='falsepass-toy-env')"
    assert first["status"] == during["status"] == again["status"] == "running"
    assert done.get("status") == "finished", done
    assert done["headline"]["false_pass_ceiling"] == 1.0
    assert full["text"].strip() and len(full["text"]) >= len(done["failing"][0]["completion"].split(" … ")[0])
    job = json.loads((tmp_path / "audits" / "falsepass-toy-env" / "job.json").read_text())
    assert (job["command"], job["state"]) == ("verify-fix", "finished")


def test_long_output_reaches_the_client_whole(tmp_path):
    """Command output is not cut: a long completion (or a long JSON digest) arrives intact."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    audit = tmp_path / "audits" / "big"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text("[env]\n")
    (audit / "probe-results.json").write_text(json.dumps({"meta": {"environment": "big"}, "results": [], "static": []}))
    text = "word " * 12_000 + "THE END"
    (audit / "completions.json").write_text(json.dumps({"abc": text}))

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "falsepass.cli", "mcp"])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("falsepass_completion", {"env": "big", "completion_id": "abc", "workdir": str(tmp_path)})
                return json.loads(result.content[0].text)

    assert asyncio.run(go())["text"].strip() == text.strip()
