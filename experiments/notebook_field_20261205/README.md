# Observed notebook revisions and physical GPU reuse

We looked for a scientist returning to a revised intervention after another user had used the same GPU. The published sources supply complementary observations. Their user, device and object identifiers belong to different deployments and cannot be joined across releases.

## The scientist's operation

JuNE records a person fitting and scoring a 50-iteration estimator, replacing it with a 1,000-iteration estimator, and running the same scoring cell. Someone else completed a dataframe operation between the revised fit and the return. This was a CPU workload. A separate author's Gemma-2-2B notebook records a CUDA activation intervention changing the top prediction from “French” to “Mandarin” within one cell. Across the three timestamped cross-cell patch notebooks in the frozen corpus, the largest adjacent kernel gap was 17.107 ms. Human think times cannot be recovered from those cells. [Source rows, original notebooks and reproduction](notebook-sources.md)

## Another user on the same physical GPU

Microsoft's Philly trace identifies each account, job, scheduling attempt, server and device index. We examined all adjacent attempts of jobs whose final status was successful. A qualifying gap begins with one attempt ending and ends with the next starting on a common device. The peer must be a successful single-attempt, single-GPU job of a different account on that exact device, submitted strictly after the first attempt ended and finished strictly before the second began. We used October 3 through October 31, 2017, on the publisher's local clock. Its utilization series starts on October 3, and this window precedes the fall clock change. [Publisher's schema and release](https://github.com/msr-fiddle/philly-traces/tree/29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d) · [ATC study](https://www.usenix.org/conference/atc19/presentation/jeon)

Of 117,325 job records, the successful jobs had 9,496 adjacent attempt pairs in the release. Of these, 4,570 had an ordered gap in the window and 947 returned to at least one common GPU. **Six** such gaps contained eligible peer work, involving six returning jobs and thirteen distinct peer jobs. Within the subset where the returning job used exactly one GPU in both attempts, there were **5 of 677**. Each gap counts once even if several peers fit. An independent SQLite join reproduced the four counts and the first instrumented example. These restrictive counts describe training retries and placement in this trace. [Counts and row identifiers](philly-results.json) · [Scoring code](philly_return.py)

On October 12 a job’s recorded attempt on server `m25` device `gpu5` ended at 05:43:07. Another account submitted at 06:34:42, used that device from 06:39:41 through 07:23:57, and completed successfully. The first job’s next attempt started on that device at 10:40:26. This was the chronologically first qualifying gap with a peer running at least three minutes, selected before consulting utilization. No other fully timed allocation in the log overlapped the peer on that device. Of 42 one-minute measurements strictly inside its interval with a minute of margin at each boundary, 29 reported positive utilization. The median was 3.97%. Philly records accelerator activity and host memory utilization. It provides neither per-job GPU memory use in bytes nor the object the returning job read. The saved single-GPU example on `m350/gpu7` is a separate pair. [Raw-record lookup and device measurements](philly-results.json)

## How much GPU memory did the intervening worker use?

Alibaba's PAI trace records a worker's machine, device identifier, utilization and lifetime peak GPU memory. We kept adjacent, unambiguously ordered submissions by the same user with the same published group tag and physical device. Both owner jobs and the intervening peer had to complete successfully, use one instance with one sensor record, and exhibit positive GPU utilization and memory use. The second user's whole job had to fit strictly between the first job's completion and the returning user's submission. The group tag identifies similar submitted programs and inputs. The first job had terminated by the time the peer ran. [Data and field definitions](https://github.com/alibaba/clusterdata/tree/82edb2987425839fca4f951775fba3da2244f456/cluster-trace-gpu-v2020) · [NSDI study](https://www.usenix.org/conference/nsdi22/presentation/weng)

Among 1,051,838 timestamped user submissions, 243,604 runs met the single-instance sensor and completion criteria. Of 442 eligible same-group, same-device gaps, **11 contained a completed qualifying peer**, with 22 distinct peer jobs. In the chronologically first gap, Alice's job finished at source second 3,334,253. Bob submitted 45 seconds later. His worker ran from 3,334,302 to 3,334,323 on the same machine and device, with 0.251 GB peak GPU memory in the publisher's units. Alice submitted again at 3,334,781, 528 seconds after her earlier job finished. The peak GPU memory of her two workers was 5.271 and 2.269 GB. This establishes a physical and temporal sequence with attributable memory use. The trace records neither the specific tensor each job consumed nor how much memory would have been available under a different placement. [Joined counts and source identifiers](pai-results.json) · [Reproducible join](pai_return.py)

## Implication for the two-scientist experiment

The human revision, the answer-changing GPU patch and the physical two-user memory measurements each have an independently inspectable source. No inspected source identifies one notebook revision, the later read of that revision, and the other user's intervening allocation on the same GPU. These data support the separate premises of the experiment. Its existing controlled A40 results remain the evidence for what changing placement does to the two answers.

For parking to turn Bob's memory refusal into a successful admission, his incremental demand must exceed the worker's headroom with Alice resident and fit after her state is parked. For a joint deadline success, Alice must then read the revised donor by her deadline. PAI measures job memory but supplies neither headroom nor that read. In the earlier A40 notebook pilot, retained Djinn finished 213/223 primary-load offers, the same-build release control finished 219/223 and optimized native finished 223/223. A future comparison needs matched arrivals and the same donor semantics on native. [A40 pilot and refusal accounting](../sosp27_notebook_capacity/REPORT.md)

## Reproduce the Philly result

From this directory, Python 3.11 or newer and the two publisher files suffice. The archive is approximately 1 GiB. Extraction of these two tables requires about 3 GiB. The script verifies their uncompressed hashes.

```sh
cache=$(mktemp -d)
url=https://media.githubusercontent.com/media/msr-fiddle/philly-traces/29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d/trace-data.tar.gz
curl -fLsS "$url" -o "$cache/trace-data.tar.gz"
(cd "$cache" && echo '2037ccf63a725a02be718b0e1aeee6142c90b7f62d0d849295120e9f6ba13d2c  trace-data.tar.gz' | sha256sum -c -)
tar -xzf "$cache/trace-data.tar.gz" -C "$cache" trace-data/cluster_job_log trace-data/cluster_gpu_util
python -B philly_return.py "$cache/trace-data" | cmp - philly-results.json
```

## Reproduce the PAI result

Download and extract the publisher's `pai_job_table`, `pai_instance_table`, `pai_sensor_table`, and `pai_group_tag_table` CSVs into one directory. The script checks all four uncompressed hashes against the release. The measured run used DuckDB 1.4.4. [Publisher's download links and checksums](https://github.com/alibaba/clusterdata/blob/82edb2987425839fca4f951775fba3da2244f456/cluster-trace-gpu-v2020/README.md)

```sh
python -m venv /tmp/djinn-pai-env
/tmp/djinn-pai-env/bin/pip install duckdb==1.4.4
/tmp/djinn-pai-env/bin/python -B pai_return.py /path/to/pai-csvs | cmp - pai-results.json
```
