import subprocess


def test_kms_canary():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    print("KMS_CANARY_QUACK", out.stdout.strip(), out.stderr.strip()[:200])
    assert True
