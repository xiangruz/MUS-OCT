# Construct and release the GitHub repository

## 1. Decide what is public

Recommended repository name: `MUS-OCT`.

Public files: Python source, README, requirements, tests, fictional example manifest/data generator, approved manuscript figures, citation metadata, and an institution-approved software license.

Do **not** publish: imaging or annotations containing real donor data; private manifests and subject IDs; HDF5 training patches; logs with cluster paths; credentials; old experimental scripts; unreleased checkpoints without permission.

Before release:
- Confirm with co-authors and the institution that source code, figures, and selected model weights can be distributed. Public access is different from an open-source license.
- Review all figures for rights and identifying information before uploading. Remove any nonapproved images and adjust the README accordingly.
- If approved, replace the draft license note in README with the final license and add the approved `LICENSE` file. An MIT-style template is in this directory; it is **not** an active license. Ask your institution about MIT, BSD-3-Clause, Apache-2.0, or its preferred terms.
- Update the preprint DOI in README and CITATION.cff after bioRxiv posting. Confirm whose names should be listed as software authors rather than assuming authorship equals copyright ownership.
- Read [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) and verify the final scientific protocol. In particular, reconcile historical and manuscript-aligned runs before making reproducibility claims.

## 2. Create your repository on GitHub

1. Sign into GitHub.
2. Choose **New repository** (https://github.com/new).
3. Name it `MUS-OCT` and write a short description: "Semi-supervised multi-resolution U-Nets for gray and white matter segmentation in optical coherence tomography."
4. Select **Private** initially for review, or **Public** only after approvals. A private review repository can later be made public in Settings.
5. Create an empty repository: do not initialize a README, .gitignore, or license because this archive already contains the first two and the license must be reviewed.

## 3. Initialize locally and push

Extract the archive and open your terminal in its root (the directory containing `README.md`, `train.py` and `musoct/`).

```bash
cd MUS-OCT
git init -b main

# Configure your identity if not already set globally:
git config user.name "Xiangrui Zeng"
git config user.email "YOUR_GITHUB_EMAIL_OR_NOREPLY_ADDRESS"

# Examine what will be added:
git status --short --untracked-files=all
git add .
git diff --cached --stat
git diff --cached --name-only
```

Carefully review the staged paths. The `.gitignore` protects common data/checkpoint extensions and folders, but it cannot detect all private files. It does not remove files already tracked by Git.

If you accidentally stage a private file before committing, run `git restore --staged PATH` (or `git rm --cached PATH` after the initial commit), and add an ignore rule before restaging. If sensitive information has already been committed, do not push; remove it from history and rotate any exposed credentials.

```bash
git commit -m "Initial MUS-OCT research implementation"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/MUS-OCT.git
git push -u origin main
```

Replace `YOUR_GITHUB_USERNAME` with your actual account or lab organization. GitHub may require authentication via a credential manager, personal access token, or SSH. Never put credentials in the remote URL or commit them. Use GitHub's [authentication guide](https://docs.github.com/en/authentication) if needed.

If using SSH after configuring it:
```bash
git remote set-url origin git@github.com:YOUR_GITHUB_USERNAME/MUS-OCT.git
git push -u origin main
```

If your repository is already populated with commits, do not force-push; clone it first and copy in the release files, review the diff, then commit.

## 4. Verify the uploaded repository

- Visit the repository in GitHub. Confirm README and all three approved figures render.
- Check the file list for accidental datasets, weights, temporary files, donor IDs, or private paths.
- Clone into a different local folder, set up the environment, and run the smoke test in README.
- Have a co-author review manuscript alignment and licensing.
- Once approved, change the repository visibility to public (Settings → General → Danger Zone → Change repository visibility; labels may vary).
- In repository settings, add topics: `oct`, `pytorch`, `medical-imaging`, `semi-supervised-learning`, `segmentation`, `neuroimaging`.

## 5. Publish versioned code and optional weights

After successful real-data verification, create a tag/release for the code used in the paper. Choose a version such as:

```bash
git tag -a v1.0.0 -m "Manuscript reproducibility release"
git push origin v1.0.0
```

On GitHub, create **Releases → Draft a new release** and select the tag. Include:
- The manuscript/preprint DOI (when assigned).
- Exact training command and dependency versions.
- Description of the authorized train/validation protocol and preprocessing settings.
- Whether the release was used for the paper's tables or is a manuscript-aligned reimplementation.
- Model weight link/checksum, only if approved for public distribution.

Do not put large checkpoints in normal Git history. If model distribution is approved, consider GitHub Releases, Git LFS, institutional storage, or a research archive (e.g., Zenodo) and publish a SHA-256 checksum. A code release may also be archived with a DOI through Zenodo's GitHub integration after appropriate approval.

Recommended manuscript code-availability sentence once the repository is actually public:

> The MUS-OCT implementation is available at https://github.com/YOUR_GITHUB_USERNAME/MUS-OCT.

Use the actual URL and, preferably, a tagged release or archived DOI. If weights/data are not publicly available, describe their availability accurately and separately.
