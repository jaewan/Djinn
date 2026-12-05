"""Join repeated PAI submissions with per-worker physical GPU memory observations."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb


# Field order and uncompressed hashes published with Alibaba's PAI 2020 trace.
TABLES = {
    "job": ("379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c",
            "job_name job_id actor status submitted finished"),
    "instance": ("b179f7d7e0927a6663d719b728c92640447c5a0fc3c6e4edff31e7207ab9dd17",
                 "job_name task instance_name worker job_id status launched ended machine"),
    "sensor": ("12dd9929b70f3efe18d1279d9873e3a519c64f431613b23b059ed8c46a376dd7",
               "job_name task worker job_id machine gpu cpu util ram peak_ram gpu_mem peak_gpu_mem "
               "network_in network_out reads writes"),
    "group_tag": ("d23fcb56d88b2976fda4a62708d77b2a8c98635c4b443f100ed5553d4cd07fbe",
                  "job_id actor gpu_type group_tag workload"),
}


def source_records(directory, example):
    """One-based CSV record numbers for the witness in the four original tables."""
    names = {example["first_id"]: ("first", example["prior_job_name"], example["actor"]),
             example["peer_id"]: ("peer", example["peer_job_name"], example["peer_actor"]),
             example["next_id"]: ("next", example["next_job_name"], example["actor"])}
    result = {}
    for table, (_, header) in TABLES.items():
        fields = header.split()
        job_col = fields.index("job_id")
        owner_field = "actor" if table == "group_tag" else "job_name"
        owner_col = fields.index(owner_field)
        wanted = {job: (role, actor if table == "group_tag" else name)
                  for job, (role, name, actor) in names.items()
                  if role != "peer" or table != "group_tag"}
        found = {}
        with (directory / f"pai_{table}_table.csv").open(newline="") as source:
            for number, row in enumerate(csv.reader(source), 1):
                identity = wanted.get(row[job_col])
                if identity and row[owner_col] == identity[1]:
                    found[identity[0]] = number
                    if len(found) == len(wanted):
                        break
        if len(found) != len(wanted):
            raise ValueError(f"missing {table} record for selected three-job interval")
        result[table] = found
    return result


def screen(db, directory):
    for name, (expected, fields) in TABLES.items():
        path = directory / f"pai_{name}_table.csv"
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"{path.name} differs from the public release")
        db.read_csv(str(path), header=False, columns={key: "VARCHAR" for key in fields.split()},
                    delimiter=",").create_view(name)

    db.execute("""
        CREATE TEMP TABLE jobs AS
        SELECT row_number() OVER () AS idx, job_id, job_name, actor, status,
               submitted::DOUBLE AS submitted, finished::DOUBLE AS finished
        FROM job WHERE actor IS NOT NULL AND submitted IS NOT NULL;
        CREATE TEMP TABLE adjacent AS
        SELECT idx AS first_idx, lead(idx) OVER w AS next_idx FROM jobs
        WINDOW w AS (PARTITION BY actor ORDER BY submitted, job_id)
        QUALIFY lag(submitted) OVER w IS DISTINCT FROM submitted
            AND lead(submitted) OVER w > submitted
            AND lead(submitted, 2) OVER w IS DISTINCT FROM lead(submitted) OVER w;

        CREATE TEMP TABLE single_sensors AS
        WITH grouped AS (
            SELECT j.idx, first(s.task) AS task, first(s.worker) AS worker, first(s.machine) AS machine,
                   first(s.gpu) AS gpu, first(s.util)::DOUBLE AS util,
                   first(s.gpu_mem)::DOUBLE AS average_gb, first(s.peak_gpu_mem)::DOUBLE AS peak_gb
            FROM sensor s JOIN jobs j USING (job_id, job_name) WHERE j.status = 'Terminated'
            GROUP BY j.idx HAVING count(*) = 1
        )
        SELECT g.*, j.job_id, j.job_name FROM grouped g JOIN jobs j USING (idx)
        WHERE regexp_full_match(g.gpu, '/dev/nvidia[0-9]+') AND g.util > 0 AND g.average_gb > 0
              AND g.peak_gb >= g.average_gb;

        CREATE TEMP TABLE runs AS
        WITH single_instances AS (
            SELECT s.idx, first(i.task) AS task, first(i.worker) AS worker, first(i.machine) AS machine,
                   first(i.status) AS status, first(i.launched)::DOUBLE AS launched, first(i.ended)::DOUBLE AS ended
            FROM instance i JOIN single_sensors s USING (job_id, job_name)
            GROUP BY s.idx HAVING count(*) = 1
        )
        SELECT j.idx, j.job_id, j.job_name, j.actor, j.submitted, j.finished, i.launched, i.ended,
               i.worker, i.machine, s.gpu, s.util, s.average_gb, s.peak_gb
        FROM single_instances i JOIN single_sensors s USING (idx, task, worker, machine)
        JOIN jobs j ON j.idx = i.idx
        WHERE i.status = 'Terminated' AND j.submitted <= i.launched AND i.launched < i.ended
              AND i.ended <= j.finished;
        CREATE TEMP TABLE owner_gaps AS
        WITH tags AS (
            SELECT r.idx, first(t.group_tag) AS group_tag FROM group_tag t JOIN runs r USING (job_id, actor)
            GROUP BY r.idx HAVING count(*) = 1 AND length(trim(first(t.group_tag))) > 0
        )
        SELECT pair.*, a.actor, a.machine, a.gpu, a.finished AS prior_finish, z.submitted AS next_submit, t.group_tag
        FROM adjacent pair JOIN runs a ON a.idx = pair.first_idx
        JOIN runs z ON z.idx = pair.next_idx AND z.machine = a.machine AND z.gpu = a.gpu AND z.actor = a.actor
        JOIN tags t ON t.idx = a.idx JOIN tags u ON u.idx = z.idx AND u.group_tag = t.group_tag
        WHERE a.finished < z.submitted;
        CREATE TEMP TABLE matches AS
        SELECT g.first_idx, g.next_idx, p.idx AS peer_idx
        FROM owner_gaps g JOIN runs p ON g.machine = p.machine AND g.gpu = p.gpu AND g.actor <> p.actor
          AND p.submitted > g.prior_finish AND p.submitted < g.next_submit AND p.finished < g.next_submit
    """)
    n_jobs, n_ids = db.execute("SELECT count(*), count(DISTINCT job_id) FROM jobs").fetchone()
    if n_jobs != n_ids:
        raise ValueError("job IDs are ambiguous in the release")
    query = db.execute("""
        SELECT a.job_id AS first_id, z.job_id AS next_id, g.actor, g.machine, g.gpu, g.prior_finish, g.next_submit,
               g.group_tag, a.job_name AS prior_job_name, z.job_name AS next_job_name,
               a.peak_gb AS prior_peak_gb, z.peak_gb AS next_peak_gb,
               a.worker AS prior_worker, z.worker AS next_worker, a.util AS prior_util_percent,
               z.util AS next_util_percent, a.average_gb AS prior_average_gb, z.average_gb AS next_average_gb,
               a.submitted AS prior_submit, a.launched AS prior_start, a.ended AS prior_end,
               z.launched AS next_start, z.ended AS next_end, z.finished AS next_finish,
               p.actor AS peer_actor, p.job_id AS peer_id, p.job_name AS peer_job_name, p.worker AS peer_worker,
               p.submitted AS peer_submit, p.launched AS peer_start, p.ended AS peer_end,
               p.finished AS peer_finish, p.average_gb AS peer_average_gb, p.peak_gb AS peer_peak_gb,
               p.util AS peer_util_percent
        FROM matches m JOIN owner_gaps g USING (first_idx, next_idx)
        JOIN runs a ON a.idx = m.first_idx JOIN runs z ON z.idx = m.next_idx JOIN runs p ON p.idx = m.peer_idx
        ORDER BY prior_finish, first_id, next_id, peer_submit, peer_id LIMIT 1
    """)
    row = query.fetchone()
    example = dict(zip([field[0] for field in query.description], row)) if row else None
    if example:
        example["source_records"] = source_records(directory, example)
    return {
        "timestamped_jobs": n_jobs,
        "single_instance_sensor_runs": db.execute("SELECT count(*) FROM runs").fetchone()[0],
        "same_group_device_gaps": db.execute("SELECT count(*) FROM owner_gaps").fetchone()[0],
        "gaps_with_peer": db.execute("SELECT count(DISTINCT first_idx) FROM matches").fetchone()[0],
        "distinct_peer_jobs": db.execute("SELECT count(DISTINCT peer_idx) FROM matches").fetchone()[0],
        "gap_peer_matches": db.execute("SELECT count(*) FROM matches").fetchone()[0],
        "returning_actors": db.execute(
            "SELECT count(DISTINCT actor) FROM owner_gaps SEMI JOIN matches USING (first_idx)"
        ).fetchone()[0],
        "observed_devices": db.execute(
            "SELECT count(DISTINCT (machine, gpu)) FROM owner_gaps SEMI JOIN matches USING (first_idx)"
        ).fetchone()[0],
        "example": example,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the four uncompressed PAI tables")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch, duckdb.connect(config={
        "threads": 2, "memory_limit": "4GB", "temp_directory": scratch,
        "preserve_insertion_order": False,
    }) as db:
        print(json.dumps(screen(db, args.directory), sort_keys=True, indent=2))
