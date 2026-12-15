"""Acquire one healthy Vast CI box. Only a failed admission can change GPU count."""

import json
import os
import signal
import time

import gpubox
from gpubox.cli import github_output, write_summary


def report(spec, result):
    # A missing healthy box can be recovered by the next size; an unresolved rental
    # is worth an Actions warning even when this race produced a winner.
    for iid in result.left:
        print(f"::warning::Instance {iid} is not confirmed destroyed; gpubox down retries")
    for attempt in result.unanswered:
        print(f"::warning::Create got no answer; gpubox down will look for tag {attempt.tag}")
    write_summary(spec, result)


def rent(config, image, name, *, replacement=False):
    # After an admitted box is lost, buy at most one more single GPU, no race.
    sizes = [1] if replacement else config["gpu_counts"]
    deadline = time.monotonic() + 450 * len(sizes)
    defaults = gpubox.Policy()
    min_window = defaults.startup_timeout + defaults.cleanup_reserve
    for i, n in enumerate(sizes):
        sizes_left = len(sizes) - i
        spec = gpubox.Spec(
            image=image,
            gpus=(config["gpu"],),
            num_gpus=n,
            capability=tuple(map(int, config["capability"].split("."))),
            max_dph_per_gpu=config["max_dph"],
            min_vram_mib=config["min_vram_mib"],
            min_cuda=13.2,
            min_ram_gb=max(64, 32 * n),
            must_reach=("https://github.com/",),
            ttl_min=55 if replacement else 65,
        )
        # Share unused time across the remaining sizes. Don't buy an attempt without
        # time for a full SSH startup window and gpubox's cleanup reserve.
        remaining = deadline - time.monotonic()
        if remaining <= min_window:
            raise TimeoutError(f"Only {remaining:.0f}s left to start and clean up {spec.gpu_text}")
        policy = gpubox.Policy(
            overall_timeout=max(min_window, remaining / sizes_left),
            max_attempts=1 if replacement else (4 if sizes_left == 1 else 2),
            # Never race more GPUs than two primary boxes (2 B200s / 4 RTX 5090s).
            spare=0 if replacement or n > sizes[0] else 1,
        )
        try:
            gpubox.up(
                spec,
                namespace="quack-ci",
                name=name,
                policy=policy,
                # Publish before create so the always() cleanup works even on cancellation.
                on_run_id=lambda run: github_output(run_id=run),
                on_result=lambda result, run: report(spec, result),
                teardown_on_failure=False,
            )
        except gpubox.NoBoxes:
            if sizes_left == 1:
                raise
            # Confirm destruction and close this receipt before up can publish another.
            # If down fails, propagate the error: final cleanup still has this run's ID.
            gpubox.down()
            print(f"No healthy {spec.gpu_text} box; next size is {sizes[i + 1]}.")
        else:
            jobs = 24 if config["leg"] == "b200" and n == 1 else 8 * n
            github_output(compile_jobs=jobs)
            return jobs


def interrupt_on_sigterm():
    # As in the CLI, let gpubox roll back in flight on cancellation. The workflow's
    # always() down step independently finishes cleanup using the published receipt.
    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)


def rent_from_env(*, replacement=False):
    env = os.environ
    return rent(
        json.loads(env["RENTAL_CONFIG"]),
        env["IMAGE_CU132"],
        f"{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}-{env['LEG']}",
        replacement=replacement,
    )


def main():
    interrupt_on_sigterm()
    rent_from_env()


if __name__ == "__main__":
    main()
