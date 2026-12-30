"""upstream: locate the audited tree in a repository and compare it file by file."""

from pathlib import Path

from falsepass import upstream


class FakeGitHub:
    def __init__(self, files):
        self.files = files

    def api(self, path, raw=False):
        if path.startswith("search/code") and "filename:pyproject.toml" in path:
            return {"items": [{"repository": {"full_name": "someone/envs"}}]}
        if path.startswith("search/code"):
            return {"items": [{"repository": {"full_name": "other/unrelated"}}]}
        repo = path.split("/")[1] + "/" + path.split("/")[2]
        if path == f"repos/{repo}":
            return {"default_branch": "master", "license": None, "pushed_at": "2026-09-19T00:00:00Z", "has_issues": True}
        if "/git/trees/" in path:
            tree = self.files if repo == "someone/envs" else {"README.md": ""}
            return {"tree": [{"path": p, "type": "blob"} for p in tree]}
        if "/contents/" in path:
            return self.files[path.split("/contents/")[1].split("?")[0]]
        if "/pulls?state=open" in path:
            return [{}] * 3
        if "/pulls?state=closed" in path:
            return [{"merged_at": "x", "author_association": "OWNER"}, {"merged_at": "x", "author_association": "CONTRIBUTOR"}, {}]
        raise AssertionError(path)


def test_finds_the_tree_under_a_prefix_ignores_line_endings_and_reports_facts(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\nverifiers = "0.3.1"\n')
    (audit / "src" / "demo" / "env.py").write_text("a = 1\r\nb = 2\r\n")
    (audit / "src" / "demo" / "grade.py").write_text("x = 1\n\nclass DemoGradingTask:\n    pass\n")
    gh = FakeGitHub({"environments/demo/demo/env.py": "a = 1\nb = 2\n", "environments/demo/demo/grade.py": "x = 2\n\nclass DemoGradingTask:\n    pass\n",
                     "environments/demo/pyproject.toml": '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["verifiers>=0.4.0", "datasets"]\n'})
    [match] = upstream.locate(audit, gh)
    assert match.repo == "someone/envs" and match.prefix == "environments/demo/"
    assert match.same == ["demo/env.py"] and match.differ == ["demo/grade.py"]
    assert match.verdict == "partly changed since the audit"
    text = upstream.describe([match])
    assert "default branch master" in text and "licence none" in text and "3 open PRs" in text
    assert "1 of the last 2 merged PRs from outside" in text
    assert "upstream pyproject version 0.1.0 (audited release 1, DIFFERENT)" in text and "datasets" in text


def test_identifiers_prefer_long_public_names():
    files = {"a.py": "class MathsTask:\n    def inner_method(self): pass\n\ndef load_environment(): pass\ndef score_one_answer(): pass\n"}
    assert upstream.identifiers(files) == ["score_one_answer", "inner_method", "MathsTask"]


def test_repositories_the_package_names_are_tried_first(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n'
                                    'project_urls = ["Source, https://github.com/Named/home.git"]\n')
    (audit / "src" / "demo" / "env.py").write_text('"""Lives in github.com/someone/envs; see https://github.com/sponsors/x. Also github.com/someone/envs."""\na = 1\n')
    assert upstream.declared(audit / "src", ["Source, https://github.com/Named/home.git"]) == ["Named/home", "someone/envs"]
    gh = FakeGitHub({"hub/demo/demo/env.py": '"""Lives in github.com/someone/envs; see https://github.com/sponsors/x. Also github.com/someone/envs."""\na = 1\n'})
    [match] = upstream.locate(audit, gh)
    assert match.repo == "someone/envs" and match.same == ["demo/env.py"]


def test_of_two_copies_of_the_tree_the_identical_one_is_compared(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n')
    (audit / "src" / "demo" / "env.py").write_text("a = 1\n")
    gh = FakeGitHub({"demo/env.py": "a = 2\n", "hub/demo/demo/env.py": "a = 1\n"})
    [match] = upstream.locate(audit, gh, repo="someone/envs")
    assert match.prefix == "hub/demo/" and match.verdict == "identical to the audit"


def test_a_search_hit_without_the_audited_files_is_not_presented_as_the_source(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n')
    (audit / "src" / "demo" / "env.py").write_text("a = 1\n")
    text = upstream.describe(upstream.locate(audit, FakeGitHub({"other/file.py": ""}), repo="other/unrelated"))
    assert text.startswith("no repository found that holds the audited files")


def test_a_file_of_the_same_name_with_unrelated_content_does_not_name_the_source(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n')
    (audit / "src" / "demo" / "grade.py").write_text("import json\n\n\ndef reward(completion, answer):\n    return float(completion == answer)\n")
    gh = FakeGitHub({"environments/demo/demo/grade.py": "class SchemaDrift:\n    def report(self):\n        return {}\n"})
    assert upstream.locate(audit, gh) == []  # a search hit: not the answer, so not shown
    assert upstream.describe([]).startswith("no repository found that holds the audited files")
    [match] = upstream.locate(audit, gh, repo="someone/envs")
    assert match.same == [] and match.differ == [] and match.unrelated == ["demo/grade.py"]
    assert match.verdict == "no audited file found (a file of the same name is unrelated)"
    text = upstream.describe([match])
    assert text.startswith("no repository found that holds the audited files") and "same name, unrelated content: demo/grade.py" in text
    assert upstream.related("a = 1\nb = 2\nc = 3\n", "a = 1\nx = 9\ny = 8\n")  # a third of the lines shared: a rewrite, still related



def test_an_openenv_audit_is_read_from_its_space_clone(tmp_path: Path):
    audit = tmp_path / "my-space"
    (audit / "space" / "server").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "hf/someone/my-space"\nframework = "openenv"\nversion = "1"\n'
                                    f'source = "{audit / "space"}"\n')
    (audit / "space" / "server" / "env.py").write_text("a = 1\n")
    folder, package, owner = upstream.source_of(audit, {"id": "hf/someone/my-space", "framework": "openenv",
                                                        "source": str(audit / "space")})
    assert (folder, package, owner) == (audit / "space", "my-space", "someone")  # it raised: no audited files under src
    assert upstream.source_of(audit, {"id": "hf/someone/my-space", "framework": "openenv"})[0] == audit / "space"
    assert upstream.hosted_space("hf/someone/my-space") == "https://huggingface.co/spaces/someone/my-space"
    assert upstream.hosted_space("o/demo") == ""
    gh = FakeGitHub({"server/env.py": "a = 1\n"})
    [match] = upstream.locate(audit, gh, repo="someone/envs")
    assert match.same == ["server/env.py"]
    # a Space need not declare a version (no pyproject.toml, none in openenv.yaml): it raised KeyError
    (audit / "env.toml").write_text(f'[env]\nid = "hf/someone/my-space"\nframework = "openenv"\nsource = "{audit / "space"}"\n')
    [match] = upstream.locate(audit, gh, repo="someone/envs")
    assert match.same == ["server/env.py"] and match.facts["audited_version"] == ""
    match.facts.update(upstream_version="0.3.0", upstream_dependencies=["openenv"])  # the repository declares one: nothing to compare with
    told = upstream.describe([match])
    assert "the audited source declares no version" in told and "DIFFERENT" not in told
    match.facts["audited_version"] = "0.2.0"
    assert "audited release 0.2.0, DIFFERENT" in upstream.describe([match])


CHECK_TS = "export function checkReply(reply: string, want: string) {\n  const got = reply.trim();\n  if (!got) {\n    return 0;\n  }\n  return got === want ? 1 : 0;\n}\n"


def test_a_typescript_grader_behind_a_python_loader_is_found(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo" / "bundled" / "scoring").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n'
                                    'project_urls = ["Source, https://github.com/someone/envs"]\n')
    (audit / "src" / "demo" / "__init__.py").write_text("")  # empty: the same everywhere, so not compared
    (audit / "src" / "demo" / "env.py").write_text("import subprocess\n")
    (audit / "src" / "demo" / "bundled" / "scoring" / "check.ts").write_text(CHECK_TS)
    (audit / "src" / "demo" / "bundled" / "scoring" / "seed.ts").write_text("export const startSeed = 4;\n")
    files = upstream.audited_files(audit / "src")
    assert list(files) == ["demo/bundled/scoring/check.ts", "demo/bundled/scoring/seed.ts", "demo/env.py"]
    assert upstream.identifiers(files) == ["checkReply", "startSeed"]

    class Counting(FakeGitHub):
        asked: list = []

        def api(self, path, raw=False):
            self.asked.append(path)
            answer = super().api(path, raw)
            if "/git/trees/" in path:
                answer["tree"] = [{**t, "sha": upstream.blob_sha(self.files.get(t["path"], ""))} for t in answer["tree"]]
            return answer

    gh = Counting({"scoring/check.ts": CHECK_TS, "scoring/seed.ts": "export const startSeed = 5;\n", "README.md": ""})
    [match] = upstream.locate(audit, gh)
    assert (match.repo, match.cut, match.prefix) == ("someone/envs", "demo/bundled/", "")
    assert match.same == ["demo/bundled/scoring/check.ts"] and match.missing == ["demo/env.py"]
    assert "path / for the package's demo/bundled/: 1 same" in upstream.describe([match])
    assert not any("contents/scoring/check.ts" in p for p in gh.asked)  # its checksum in the tree listing was enough


def test_a_small_file_of_the_same_name_in_another_folder_proves_nothing(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n')
    (audit / "src" / "demo" / "__init__.py").write_text("from .env import load_environment\n")
    [match] = upstream.locate(audit, FakeGitHub({"other/__init__.py": "from .env import load_environment\n"}), repo="someone/envs")
    assert not match.same and match.missing == ["demo/__init__.py"]


def test_no_search_when_the_named_repository_holds_the_files(tmp_path: Path):
    audit = tmp_path / "demo"
    (audit / "src" / "demo").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n'
                                    'project_urls = ["Source, https://github.com/someone/envs"]\n')
    (audit / "src" / "demo" / "env.py").write_text("a = 1\n")

    class NoSearch(FakeGitHub):
        def api(self, path, raw=False):
            assert not path.startswith("search/")
            return super().api(path, raw)

    [match] = upstream.locate(audit, NoSearch({"demo/env.py": "a = 1\n"}))
    assert match.verdict == "identical to the audit"


def test_a_named_repository_with_only_some_of_the_files_does_not_end_the_search(tmp_path: Path):
    """A helper copied from a benchmark the source links to: that repository holds one file, the package's own holds both."""
    audit = tmp_path / "demo"
    (audit / "src").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nmodule = "demo"\nversion = "1"\n'
                                    'project_urls = ["Benchmark, https://github.com/bench/original"]\n')
    helper = "".join(f"def check_{i}(x):\n    return x == {i}\n" for i in range(12))
    own = "from metrics import check_1\n" + "".join(f"def reward_{i}(x):\n    return check_1(x) * {i}\n" for i in range(12))
    (audit / "src" / "metrics.py").write_text(helper)
    (audit / "src" / "demo.py").write_text(own)

    class Two(FakeGitHub):
        def api(self, path, raw=False):
            self.files = {"metrics.py": helper} if "bench/original" in path else {"demo/demo.py": own, "demo/metrics.py": helper}
            if "/git/trees/" in path:
                return {"tree": [{"path": p, "type": "blob"} for p in self.files]}
            return super().api(path, raw)

    first = upstream.locate(audit, Two({}))[0]
    assert first.repo == "someone/envs" and first.verdict == "identical to the audit"
