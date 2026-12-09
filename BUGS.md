# Bugs

## B2: Every restart fails with «Agent Access settings belong to another installation»

Fixed in 1.0.26. Measured on 2026-12-09 on the production node: every new container of Maestro on an existing `/state` ended with exit 1 and `ValueError: Agent Access settings belong to another installation. Do not copy paired credentials between Main, Dev or workstations.` Maestro stores in `settings/agent-access/runtime.json` of its app directory a hash of its machine id and its app directory and compares it at every start (`services/agent_access/state.py`, `RuntimeState._initialize`). It reads the machine id from `/etc/machine-id` or `/var/lib/dbus/machine-id`; the image had neither, so Maestro took the hostname and the MAC address of the container, which change with every container.

The image links `/etc/machine-id` to `/state/machine-id`, and the launcher writes a random id there where Maestro reads no id or an empty one, and keeps every id it reads. Where the id Maestro reads differs from the id of the last start, recorded in `/state/machine-id.bound`, the launcher removes `installation_binding` from `runtime.json`, and Maestro writes the binding of the current id itself; this covers a `/state` of an earlier version, a deployment that mounts the id of its host on such a `/state`, and an empty id file.

Regression: `tests/runtime/check_runtime.py`, `launcher_rebinds_agent_access_of_an_earlier_container` and `launcher_rebinds_agent_access_when_the_machine_id_changes`.

## B1: The pipeline builds the image a second time

Fixed in 1.0.25. The npm script `test:image` ran `npm run build` before `tests/image-contract.sh`. The reusable workflow builds the image in its step `build` and runs `npm test` afterwards, so the test step built the image once more. That build resolved the parent images again; when one had been published in between, the cache missed and the whole image was built a second time.

`test:image` no longer runs `npm run build`; the image contract checks the image the build step built. `tests/pipeline-contract.sh` checks that no npm script of the tests builds an image.

Regression: `tests/pipeline-contract.sh`, `test_reads_built_image`.
