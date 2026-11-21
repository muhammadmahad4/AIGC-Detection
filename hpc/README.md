# CityU HPC (Burgundy): team guide

Everything you need to train your own attempt on the university's GPU cluster: how it works,
where things are, how to add your code, how to get results back, and a command cheat sheet.
Ask Omer for the group account name and password: shared privately, never written in this repo.
Below, `<acct>` means the group account name.

## 1. The idea in 60 seconds

- You **log in** to a login node (`hpclogin02`). It has **no GPU**: it's for editing, `git pull`,
  copying files and submitting jobs. Never train there.
- You **submit a job**: a small shell script saying "give me 1 GPU for up to 2 hours and run this".
  The scheduler (Slurm) queues it and runs it on the GPU node `gpu-a40-02`. You can log out; the job
  keeps going. Everything it prints goes to a log file.
- Our group account may run **one job at a time** (a second one waits in the queue) and each job
  may run **at most 2 hours**. The whole team shares this one slot: say in the group chat when
  you're using it.
- Training longer than 2 hours works by **checkpointing**: save after every epoch, stop cleanly
  before 2 hours, resubmit, resume. Templates for this are in [templates/](templates/).

## 2. Where things live on the HPC

```
~/AIGC-Detection/                    a git clone of this repo (read-only: the HPC pulls, never pushes)
├── data/student_package_webp/       THE DATASET, already uploaded. Never upload it again
│   ├── train.csv                    labels (RLE) for the 5,000 training images
│   ├── train/images/                000001.webp ... 005000.webp
│   ├── test/images/                 the 500 public test images
│   └── sample_submission.csv
├── evaluation/folds_v1.csv          the shared train/validation split
├── outbox/                          gitignored: finished submission CSVs waiting to be copied to a laptop
└── attempts/
    ├── segformer/                   Omer's attempt
    │   ├── .venv/                   its Python environment (torch 2.9 + CUDA, timm, smp, ...)
    │   ├── outputs/<run>/           gitignored: checkpoints and results per run
    │   └── logs/                    gitignored: one log file per job
    └── <your-attempt>/              yours, after you push it and git pull
```

**Current best model (E001, Kaggle 0.940):**
`~/AIGC-Detection/attempts/segformer/outputs/e001_segformer_b3_f0/best.pth`

**The dataset is shared by every attempt: only read from it.** Never write, move or delete files in
`data/`; put all outputs in your own attempt folder. It exists only on the HPC: for Colab or a
laptop, download your own copy (see the root README).

**Dataset path from your code:** `../../data/student_package_webp` (relative to your attempt folder)
or `~/AIGC-Detection/data/student_package_webp` (absolute; in Python:
`Path.home() / "AIGC-Detection/data/student_package_webp"`).

## 3. The system, in numbers (measured 20 to 21 Nov 2026)

| What | Value |
|---|---|
| GPU node | `gpu-a40-02`, partition `coursework`: NVIDIA A40 (46 GB), 48 CPU cores on the node |
| Our limits (TA) | 1 GPU per job, **1 running job**, 2 submitted jobs per account, **2 hours per job** |
| Night use | Worked: jobs ran 22:00 to 02:45 on 20 to 21 Nov, despite the "daytime" note |
| GPU driver | 580.167.08 (CUDA 13.0). PyTorch 2.9.1 + CUDA 12.6 works |
| Internet | **Only through the proxy** `proxy.cityu.edu.hk:8080`. pip/uv/curl/Hugging Face use it automatically on the login node. Download pretrained weights on the login node before submitting; don't rely on downloads inside jobs |
| Storage | Home on GPFS, no quota set. We use about 36 GB (data 29 GB, segformer env 6.2 GB, about 0.8 GB per run) |
| Tools | `uv` in `~/.local/bin`. `.bashrc` is read-only: run `source $HOME/.local/bin/env` once per login to use `uv` by hand (job scripts set it themselves) |
| Speed (SegFormer-B3) | Training epoch, 4,000 crops of 768 px: 267 s (GPU at 100%). Validating 1,000 full images: 285 s. Predicting 500 test images: 4.5 min |

## 4. Your attempt on the HPC, step by step

### Step 1: write your code on your laptop

In `attempts/<name>/`. For the HPC it has to be a **Python script** (`train.py`), not a notebook:
jobs can't click through cells. If you developed in a notebook, move the code into a `.py` file
(or `jupyter nbconvert --to script my.ipynb`).

Start from the templates:
- [templates/resumable_train.py](templates/resumable_train.py): training loop that saves every
  epoch, resumes automatically, and stops before the 2-hour limit. Replace the `TODO` parts.
- [templates/slurm_job.sh](templates/slurm_job.sh): the job script. Copy to
  `attempts/<name>/scripts/slurm_job.sh` and edit the 3 marked lines.

Test on your laptop or Colab with a tiny setting first (few images, 1 to 2 epochs). Then push:

```bash
git add attempts/<name>
git commit -m "Add <name> attempt"
git push
```

### Step 2: get it onto the HPC

```bash
ssh <acct>@burgundy.hpc.cityu.edu.hk
cd ~/AIGC-Detection
git pull
cd attempts/<name>
mkdir -p logs
```

### Step 3: Python environment (once, on the login node)

Pick one:
- **Reuse the segformer environment** (quickest; has torch 2.9 + CUDA, torchvision, timm,
  segmentation-models-pytorch, numpy, pandas, pillow, scikit-learn). In your job script set
  `RUN="../segformer/.venv/bin/python train.py"`. Don't install extra packages into it.
- **Your own uv project** (if you need other packages): copy `attempts/segformer/pyproject.toml`
  into your folder, change the name and the dependency list, then:
  ```bash
  source $HOME/.local/bin/env
  uv sync          # creates .venv in your folder; uv.lock records exact versions: commit it
  ```
  Keep the `[tool.uv.index]` / `[tool.uv.sources]` part: it installs the CUDA 12.6 build of
  PyTorch that works with this GPU driver.

If your model downloads pretrained weights, run your model-building code once on the login node
so the weights land in the cache (`~/.cache/...`) before the job needs them.

### Step 4: submit and watch

```bash
sbatch scripts/slurm_job.sh --run-dir outputs/e001 --epochs 30   # args go to your train.py
squeue -u $USER             # PD = waiting, R = running, empty = finished
ls -t logs/ | head -3       # newest log first
tail -f logs/<newest>.out   # watch; Ctrl+C stops watching, not the job
```

Always do a **short test job first** (e.g. `--epochs 1` with a few images) before a long run: a
typo found after 2 hours in the queue costs the whole team.

### Step 5: checkpointing, i.e. runs longer than 2 hours

The templates handle it. What happens:
1. Your script saves `outputs/<run>/last.pt` after every epoch.
2. About 110 minutes in, before starting an epoch it can't finish, it exits with code 3.
3. The job script sees code 3 and runs `sbatch` again with the same arguments.
4. The new job (new ID, new log file) finds `last.pt` and continues from the next epoch.

Restart a run from scratch: delete its folder (`rm -rf outputs/<run>`). Re-running the same
command otherwise always resumes. To stop a chain: `scancel <job-id>` (the resubmitted job has a
new ID; check `squeue`).

### Step 6: predictions and submissions

Have your prediction script write the Kaggle CSV straight into the shared outbox, already named
the way [submissions/](../submissions/README.md) wants:

```
~/AIGC-Detection/outbox/YYYY-MM-DD_<who>_<run>_<description>.csv
```

From your attempt folder that's `../../outbox/...`. Example with the segformer predictor:

```bash
cd ~/AIGC-Detection/attempts/segformer
mkdir -p ../../outbox
sbatch scripts/slurm_predict.sh --run-dir outputs/e001_segformer_b3_f0 \
    --out ../../outbox/2026-11-21_omer_e001_segformer_b3.csv
```

Then, **on your laptop** (repo root), collect everything in the outbox, check, upload, log, commit:

```powershell
scp "<acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/outbox/*.csv" submissions/
python evaluation/check_submission.py submissions/<file>.csv
#   upload on Kaggle, then add a row to submissions/README.md with the score
git add submissions
git commit -m "Submission <run>: Kaggle 0.9xx"
git push
```

Once committed, clear it from the outbox on the HPC: `rm ~/AIGC-Detection/outbox/<file>.csv`.

**Why not commit from the HPC?** Its GitHub key is read-only on purpose: the account is shared, so
commits from it would have no real author, and edits made there would clash with what people push
from laptops. You need the CSV on your laptop to upload it to Kaggle anyway.

### Step 7: save the model (record keeping)

Every model that gets a Kaggle submission, or that we might use later, is saved on your laptop
**and** uploaded to the team's [shared Google Drive folder](https://drive.google.com/drive/folders/1VDtjXvMeXY79ZUuKRufu1ibrPEz5XuXg?usp=drive_link) (made by Omer; access restricted to the team).
The final `model.pth` for the TA is built from these, and HPC folders can get overwritten or
deleted, so the Drive copy is the one we rely on.

**Name the folder:** `YYYY-MM-DD_<who>_<method>_<run>_val<score>`, with the date it was trained and
the method, e.g. `2026-11-21_omer_segformer-b3_e001_val0.9628`. Add the Kaggle score once known:
`..._val0.9628_kaggle0.9403`.

**Download it** (laptop, repo root). `scp` gives the copy the new name on the way:

```powershell
scp -r <acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/attempts/<name>/outputs/<run> checkpoints/2026-11-21_omer_segformer-b3_e001_val0.9628
Remove-Item checkpoints\2026-11-21_omer_segformer-b3_e001_val0.9628\last.pt   # 500 MB, only for resuming training
```

**What must be in the folder** (so anyone can use the model months later without asking you):

| File | Why |
|---|---|
| the weights: `best.pth` or similar | the model itself, as a plain `state_dict` |
| the training config (`config.yaml` or your settings) | exact architecture and settings: needed to rebuild the model |
| scores (`best.json` or a note) | val score on fold 0, best threshold |
| `metrics.csv` / training log | curves for the report |
| a short `README.txt` if anything is not obvious | which code built it (attempt folder + git commit), how to load it |

**Upload** the whole folder to the shared Drive with the same name, then mention the folder name in
the Notes column of [submissions/README.md](../submissions/README.md) when you log the submission.
`checkpoints/` is gitignored: weights never go in git.

**Golden rule:** never edit tracked files on the HPC (code, configs, READMEs). Change them on your
laptop, push, `git pull`. If `git pull` complains about local changes, see the cheat sheet.

## 5. Cheat sheet

### On your laptop (PowerShell, from the repo root)

```powershell
ssh <acct>@burgundy.hpc.cityu.edu.hk                     # log in

# download from the HPC
scp "<acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/outbox/*.csv" submissions/
scp -r <acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/attempts/<name>/outputs/<run> checkpoints/<date>_<who>_<method>_<run>_val<score>
#   then delete its last.pt and upload the folder to the shared Google Drive (section 4, step 7)
scp <acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/attempts/<name>/logs/<file>.out .

# upload to the HPC (only for things not in git, e.g. extra data)
scp myfile.zip <acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/data/

# git
git pull                                   # get teammates' changes (do this before starting work)
git status                                 # what changed
git add attempts/<name> submissions        # stage your folders
git commit -m "message"
git push
```

`last.pt` files (about 500 MB, only for resuming) can be deleted after downloading a run folder.

### On the HPC

```bash
cd ~/AIGC-Detection && git pull            # latest code
source $HOME/.local/bin/env                # make uv available in this login session
cd attempts/<name> && uv sync              # after pyproject.toml / uv.lock changed

sbatch scripts/slurm_job.sh <args>         # submit
squeue -u $USER                            # queued / running
ls -t logs/ | head                         # newest logs
tail -f logs/<file>.out                    # follow a log (Ctrl+C = stop watching)
cat logs/<file>.out                        # whole log
scancel <job-id>                           # cancel a job
srun --jobid=<job-id> --overlap nvidia-smi # GPU use of a RUNNING job
sacct -u $USER -S 2026-11-20 --format=JobID,JobName,State,Elapsed,Start,End,ExitCode   # job history

du -sh ~/AIGC-Detection/* ~/AIGC-Detection/attempts/*   # disk use
/usr/lpp/mmfs/bin/mmlsquota --block-size G -u <acct>      # quota

git status                                 # should show nothing: never edit tracked files here
git checkout -- <file>                     # undo an accidental edit to a tracked file
git stash                                  # or park all local edits, then git pull again
```

### Mistakes we already made

- Typing a log file name on its own (`logs/x.out`) tries to run it: use `cat` or `tail -f`.
- Watching an old log: every job and every resubmission writes a new file. Use `ls -t logs/`.
- Pasting several lines at once sometimes inserts stray characters (`^[[200~`). Retype it.
- No `logs/` folder: the job fails silently. `mkdir -p logs` in your attempt folder.
- `nvidia-smi` on the login node: there's no GPU there. Use the `srun --overlap` line.
- A checkpoint saved from the GPU must be loaded with `map_location="cpu"` before resuming,
  or restoring the random-number state crashes (fixed in both segformer and the template).

## 6. One-time setup (done 21 Nov 2026, for reference)

### GitHub access through the proxy (read-only deploy key)

The HPC reaches the internet only through `proxy.cityu.edu.hk:8080`, and SSH needs to be told so.
`~/.ssh/config` on the HPC:

```
Host github.com
    HostName ssh.github.com
    Port 443
    User git
    IdentityFile ~/.ssh/github_deploy
    IdentitiesOnly yes
    ProxyCommand nc --proxy proxy.cityu.edu.hk:8080 --proxy-type http %h %p
```

The key was made with `ssh-keygen -t ed25519 -f ~/.ssh/github_deploy -N "" -C "cs4487-hpc"`; its
`.pub` half is added on GitHub (repo Settings, Deploy keys) **without** write access. Test:
`ssh -T git@github.com` should answer `Hi muhammadmahad4/AIGC-Detection!`. If the repo moves to a
new owner, the new owner adds the same public key again and the clone's remote is updated with
`git remote set-url origin git@github.com:<new-owner>/AIGC-Detection.git`.

### Migration from the scp-copied folder (done)

The HPC folder was converted from scp-copied files to a git clone on 21 Nov; the dataset and the
E001 run were moved into it, and `~/AIGC-old` is the old copy, to be deleted after a smoke test.

### Dataset (only if `data/` is ever missing)

From a laptop, repo root:
`scp docs\CS4487_course_project_trainingset_webp.zip <acct>@burgundy.hpc.cityu.edu.hk:~/AIGC-Detection/data/`
(4.5 min at about 55 MB/s on campus), then unzip it there:
`cd ~/AIGC-Detection/data && unzip -q CS4487_course_project_trainingset_webp.zip`.
