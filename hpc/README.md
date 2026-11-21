# CityU HPC (Burgundy): how we use it

Plain-language guide for the team. Ask Omer for the group account name and password; they are
shared privately and must never be written in this repo.

## The system, in numbers (measured 20 to 21 Nov 2026)

| What | Value |
|---|---|
| Login | `ssh <group-account>@burgundy.hpc.cityu.edu.hk` (password login). Off campus: CityU VPN may be needed |
| Login node | `hpclogin02`. **No GPU.** For editing, copying, submitting jobs. Never train here |
| Our GPU node | `gpu-a40-02`, partition `coursework`: 8× NVIDIA A40 (46 GB each), 48 CPU cores |
| Our limits (from the TA) | 1 GPU per job, **1 running job** and 2 submitted jobs per account, **2 hours per job** |
| Night use | Worked: jobs ran fine 22:00 to 02:45 on 20 to 21 Nov, despite the "daytime" note |
| GPU driver | 580.167.08 (CUDA 13.0). PyTorch 2.9.1 + CUDA 12.6 works |
| Storage | Home is `/home/Courses/cs/<group-account>` on GPFS. No quota set (shows 0 = no limit). We use about 36 GB: data 29 GB, Python environment 6.2 GB, outputs about 0.8 GB per run |
| Tools | `uv` is installed in `~/.local/bin`. `.bashrc` is read-only, so run `source $HOME/.local/bin/env` once per login before using `uv` by hand (jobs set it themselves) |

Speeds measured with SegFormer-B3 (see [attempts/segformer](../attempts/segformer/README.md)):
one training epoch of 4,000 crops at 768 px took 267 s with the GPU at 100%; validating 1,000
full-size images took 285 s; predicting the 500 test images took 4.5 min.

## How jobs work

You never run training directly. You **submit a job**: a shell script with a header that says what
it needs (1 GPU, 2 hours, ...). The scheduler (Slurm) queues it and runs it on the GPU node when the
slot is free. You can log out; the job keeps running. Its printed output goes to a log file.

Because our account can run **one job at a time**, a second job you submit waits in the queue
(`PD`) and starts by itself when the first ends. The whole team shares this one slot, so agree in
the group chat who is using it.

Jobs longer than 2 hours are killed. Our training scripts handle this: they save after every epoch,
stop just before the limit, and resubmit themselves; the new job (new ID, new log file) resumes.

## Everyday commands

```bash
sbatch <script.sh> [args]          # submit a job; prints "Submitted batch job <ID>"
squeue -u $USER                    # what is queued (PD) or running (R); empty = nothing
ls -t logs/ | head                 # newest log files first: always check this, never guess an ID
tail -f logs/<file>.out            # watch a log live; Ctrl+C stops watching, NOT the job
cat logs/<file>.out                # print a whole log
scancel <ID>                       # cancel a job
sacct -u $USER -S 2026-11-20 --format=JobID,JobName,State,Elapsed,Start,End,ExitCode
                                   # history: COMPLETED / FAILED / TIMEOUT
srun --jobid=<ID> --overlap nvidia-smi   # GPU usage of a RUNNING job (fails once it ended)
/usr/lpp/mmfs/bin/mmlsquota --block-size G -u <group-account>   # disk usage
du -sh ~/AIGC-Detection/*          # what takes space
```

Common mistakes we already made:
- Typing a log file name on its own (`logs/x.out`) tries to *run* it: use `cat` or `tail -f`.
- Watching an old log: each job (and each resubmission) writes a new file. Use `ls -t logs/`.
- Pasting multi-line commands can insert stray characters (`^[[200~`). If a command looks garbled, type it.
- Slurm does not create the log folder; a missing `logs/` makes the job fail silently. Setup scripts create it.

## Where code and files live

**Code moves through git. Big files move through `scp`.**

```
laptop ──git push──> GitHub ──git pull──> HPC ~/AIGC-Detection     (code, configs, docs)
laptop ──scp──> HPC                                                (dataset zip, once)
HPC ──scp──> laptop                                                (checkpoints, submission CSVs)
```

The HPC folder `~/AIGC-Detection` is a clone of this repo. The dataset sits in its gitignored
`data/` folder, and each attempt keeps its gitignored `outputs/` and `logs/`. The HPC only ever
**pulls**; nobody commits or pushes from the shared account.

### Getting the latest code onto the HPC

```bash
cd ~/AIGC-Detection
git pull
```

If an attempt's `pyproject.toml` changed, also run `uv sync` in that attempt's folder.

### Copying files (run these on your laptop, from the repo root)

```powershell
# a model checkpoint + its scores, into the gitignored checkpoints/ folder
scp -r <group-account>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/attempts/segformer/outputs/e001_segformer_b3_f0 checkpoints/
# a submission CSV, into submissions/ (then log it in submissions/README.md)
scp <group-account>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/attempts/segformer/outputs/e001_segformer_b3_f0/submission.csv submissions/2026-11-21_omer_e001_segformer_b3.csv
# a file up to the HPC
scp myfile.csv <group-account>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/data/
```

`last.pt` in a run folder is about 500 MB and only needed to resume training on the HPC; delete it
locally if you copied it.

### Adding a new attempt (e.g. a DINOv3 fine-tune) to the HPC

1. On your laptop, create `attempts/<name>/` with your code, a README, and a Slurm script. Easiest:
   copy `attempts/segformer/scripts/slurm_train.sh` and change the command it runs.
2. Commit and push.
3. On the HPC: `cd ~/AIGC-Detection && git pull && cd attempts/<name>`, set up your environment
   (`uv sync` if you use a `pyproject.toml`, like segformer), then `mkdir -p logs`.
4. Submit **from your attempt's folder**: `sbatch scripts/<your_script>.sh`. Inside the job,
   `$SLURM_SUBMIT_DIR` is the folder you submitted from.
5. Read the data from `../../data/student_package_webp/` and the folds from
   `../../shared/folds/folds_v1.csv`.

Rules for job scripts: request `--partition=coursework --gres=gpu:1 --time=02:00:00`; save
checkpoints regularly if training can exceed 2 hours; write outputs inside your attempt folder.

## One-time setup

### A. Access GitHub from the shared HPC account (read-only deploy key)

The HPC needs to read the repo without anyone's personal GitHub login on the shared account.

```bash
# on the HPC
ssh-keygen -t ed25519 -f ~/.ssh/github_deploy -N "" -C "cs4487-hpc"
cat ~/.ssh/github_deploy.pub
cat >> ~/.ssh/config <<'EOF'
Host github.com
    IdentityFile ~/.ssh/github_deploy
    IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
```

The repo owner then adds that public key on GitHub: repo, Settings, Deploy keys, Add deploy key,
paste it, and leave "Allow write access" **unticked**. Test with `ssh -T git@github.com`.
(If the repo is public, skip this and clone with the https URL.)

### B. Move from the old scp-copied folder to a git clone (keeps E001)

Before 21 Nov the HPC folder was filled by `scp`, in the old layout (code at the top level). To
switch without losing the dataset or the E001 run:

```bash
cd ~
mv AIGC-Detection AIGC-old
git clone git@github.com:muhammadmahad4/AIGC-Detection.git AIGC-Detection

# dataset: instant move on the same disk
mv AIGC-old/data AIGC-Detection/data

# E001 run + logs into the segformer attempt
mkdir -p AIGC-Detection/attempts/segformer/outputs AIGC-Detection/attempts/segformer/logs
mv AIGC-old/outputs/* AIGC-Detection/attempts/segformer/outputs/
mv AIGC-old/logs/* AIGC-Detection/attempts/segformer/logs/
# old run configs used top-level paths; point them at the new layout
sed -i 's#data_dir: data/student_package_webp#data_dir: ../../data/student_package_webp#; s#folds_csv: folds/folds_v1.csv#folds_csv: ../../shared/folds/folds_v1.csv#' \
    AIGC-Detection/attempts/segformer/outputs/*/config.yaml

# fresh environment (uses the download cache, so it is quick) + checks
cd AIGC-Detection/attempts/segformer
bash scripts/hpc_setup.sh
sbatch --time=00:20:00 --export=ALL,CONFIG=configs/smoke.yaml,FOLD=0 scripts/slurm_train.sh
```

When the smoke log ends with `exit=0`, and `ls attempts/segformer/outputs/e001_segformer_b3_f0`
shows `best.pth`, delete the old folder: `rm -rf ~/AIGC-old`.

### C. Dataset (only if `data/` is missing)

From your laptop, repo root:

```powershell
scp docs\CS4487_course_project_trainingset_webp.zip <group-account>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/data/
```

This took 4.5 min at about 55 MB/s on campus. `hpc_setup.sh` unzips it.
