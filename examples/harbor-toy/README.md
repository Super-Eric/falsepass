# harbor-toy

A task in Harbor's format with two planted defects in `tests/test.sh`: the expected number is
looked for anywhere in `count.txt`, and `summary.json` only has to exist. Needs Docker.

```bash
falsepass init examples/harbor-toy
falsepass audit harbor-toy        # H3 emptied_summary.json: an empty summary is paid in full
echo '{"task": "harbor-toy", "name": "hundreds", "expect": "wrong", "files": {"count.txt": "1200", "summary.json": "{}"}}' |
  falsepass replies harbor-toy -  # false_pass: 1200 contains 12
```
