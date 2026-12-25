import asyncio
import os
import time
import warnings

import pytest

from ohara.opd.agent import sandbox as S
from ohara.opd.agent import tools as T


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def sb(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\ny = 2\nx = 1\n")
    (src / ".git").mkdir()
    box = S.Sandbox.create(src, scratch=tmp_path / "scratch", exclude=(".git",),
                           limits=S.Limits(timeout=5, output_chars=1000), network=True)
    yield box
    box.cleanup()


def test_layout_and_stateless(sb):
    assert (sb.cwd / "a.py").exists() and not (sb.cwd / ".git").exists()
    rc, out = run(sb.run("pwd; echo $HOME; echo $PAGER; cd /; export FOO=1"))
    assert rc == 0 and out.splitlines() == [str(sb.cwd), str(sb.root / "home"), "cat"]
    rc, out = run(sb.run('pwd; echo "[$FOO]"; exit 3'))
    assert rc == 3 and out.splitlines() == [str(sb.cwd), "[]"]


def test_timeout_kills_process_group(sb):
    t = time.monotonic()
    rc, out = run(sb.run("sleep 30 & echo $! > bg.pid; sleep 30", timeout=1))
    assert rc == S.TIMEOUT_RC and "timed out" in out and time.monotonic() - t < 10
    pid = int((sb.cwd / "bg.pid").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_background_job_does_not_block(sb):
    t = time.monotonic()
    rc, out = run(sb.run("sleep 30 & echo started"))
    assert rc == 0 and "started" in out and time.monotonic() - t < 4


def test_output_cap(sb):
    rc, out = run(sb.run("python3 -c \"print('a' * 50000 + 'b' * 50000)\""))
    assert rc == 0 and len(out) < 1200 and out.startswith("a") and out.rstrip().endswith("b")
    assert "elided" in out


def test_file_size_limit(tmp_path):
    box = S.Sandbox.create(scratch=tmp_path, limits=S.Limits(file_size=1 << 20, timeout=5), network=True)
    rc, _ = run(box.run("head -c 2000000 /dev/zero > big"))
    assert rc != 0 and (box.cwd / "big").stat().st_size <= 1 << 20
    box.cleanup()
    assert not box.root.exists()


def test_network_off(tmp_path, monkeypatch):
    box = S.Sandbox.create(scratch=tmp_path, network=False, limits=S.Limits(timeout=5), isolate=False)
    if S.netns_supported():
        # /sys/class/net shows the netns of whoever mounted sysfs; if_nameindex asks the kernel.
        rc, out = run(box.run("python3 -c 'import socket; print([n for _, n in socket.if_nameindex()])'"))
        assert rc == 0 and out.strip() == "['lo']"
    monkeypatch.setattr(S, "_NETNS_OK", False)
    with pytest.warns(UserWarning, match="unshare"):
        rc, out = run(box.run("echo ok"))
    assert rc == 0 and out.strip() == "ok"
    box.network = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(box.run("true"))


def call(name, **args):
    import json
    return {"function": {"name": name, "arguments": json.dumps(args)}}


TOOLS = [T.BASH, T.EDITOR, T.SUBMIT]


def test_bash_tool_and_errors(sb):
    obs = run(T.execute(call("bash", command="echo hi"), sb, TOOLS))
    assert obs.text == "<returncode>0</returncode>\n<output>\nhi\n</output>" and not obs.error
    assert run(T.execute(call("python", code="1"), sb, TOOLS)).error
    assert run(T.execute({"function": {"name": "bash", "arguments": "{bad"}}, sb, TOOLS)).error
    assert run(T.execute(call("bash"), sb, TOOLS)).error
    obs = run(T.execute(call("submit"), sb, TOOLS))
    assert obs.submitted and obs.arguments == {}


def test_editor(sb):
    ed = lambda **a: T.edit(sb, a)  # noqa: E731
    out = ed(command="view", path="a.py")
    assert "     1\tx = 1\n     2\ty = 2" in out
    assert ed(command="view", path="a.py", view_range=[2, 2]).endswith("     2\ty = 2")
    with pytest.raises(T.EditError, match="occurs 2 times"):
        ed(command="str_replace", path="a.py", old_str="x = 1", new_str="x = 3")
    with pytest.raises(T.EditError, match="did not appear"):
        ed(command="str_replace", path="a.py", old_str="z", new_str="w")
    ed(command="str_replace", path="a.py", old_str="y = 2\nx = 1", new_str="y = 5\nx = 1")
    assert (sb.cwd / "a.py").read_text() == "x = 1\ny = 5\nx = 1\n"
    ed(command="insert", path="a.py", insert_line=0, new_str="import os")
    assert (sb.cwd / "a.py").read_text().startswith("import os\nx = 1\n")
    assert "created" in ed(command="create", path="pkg/b.py", file_text="b = 1\n")
    with pytest.raises(T.EditError, match="already exists"):
        ed(command="create", path="pkg/b.py", file_text="")
    with pytest.raises(T.EditError, match="outside"):
        ed(command="view", path="/etc/passwd")
    with pytest.raises(T.EditError, match="outside"):
        ed(command="view", path="../../x")
    listing = ed(command="view", path=".")
    assert str(sb.cwd / "pkg" / "b.py") in listing
    obs = run(T.execute(call("str_replace_editor", command="view", path="nope.py"), sb, TOOLS))
    assert obs.error and obs.text.startswith("Error:")


def test_editor_rejects_symlink_escape(sb, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden")
    (sb.cwd / "link.txt").symlink_to(secret)
    with pytest.raises(T.EditError, match="outside"):
        T.edit(sb, {"command": "view", "path": "link.txt"})
    (sb.cwd / "inner.txt").symlink_to(sb.cwd / "a.py")
    assert "x = 1" in T.edit(sb, {"command": "view", "path": "inner.txt"})


@pytest.mark.skipif(not S.isolation_supported(), reason="no user + mount namespaces here")
def test_isolation_hides_host_filesystem(tmp_path):
    secret = tmp_path / "env" / "tests" / "test_hidden.py"
    secret.parent.mkdir(parents=True)
    secret.write_text("SECRET")
    ro = tmp_path / "ro"
    ro.mkdir()
    (ro / "f").write_text("r")
    box = S.Sandbox.create(scratch=tmp_path / "scratch", network=False, extra_ro=[ro],
                           limits=S.Limits(timeout=10))
    other = S.Sandbox.create(scratch=tmp_path / "scratch")
    (other.cwd / "other.txt").write_text("other rollout")
    try:
        assert box.isolated()
        q = lambda p: run(box.run(f"cat {p}"))[0]  # noqa: E731
        assert q(secret) != 0 and q(other.cwd / "other.txt") != 0
        assert run(box.run("echo hi > x && cat x && echo t > /tmp/t && cat /tmp/t")) == (0, "hi\nt\n")
        assert run(box.run(f"cat {ro}/f"))[1] == "r" and run(box.run(f"touch {ro}/g"))[0] != 0
        assert run(box.run(f"mount -o remount,rw,bind {ro}"))[0] != 0  # capabilities dropped
        assert run(box.run("ls /proc/self"))[0] != 0
        assert run(box.run("ls /sys/class/net; python3 -c 'print(1)'"))[0] == 0
    finally:
        box.cleanup()
        other.cleanup()
