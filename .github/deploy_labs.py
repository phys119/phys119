#!/usr/bin/env python3
"""
PHYS119 Lab Deployment Tool (Stateless)

Promotes labs from origin/dev into origin/main without requiring a persistent
local clone. Each command clones the repo into a temporary directory, does its
work, then deletes the temp directory automatically.

Run from any directory on any machine that has Python, git, and GitHub auth.
"""

import fnmatch
import subprocess
import sys
import os
import json
import shutil
import tempfile
from urllib.parse import quote

# Jupyter servers the student links can point to (choose with --server).
HUB_URLS = {
    "open": "https://open.jupyter.ubc.ca/jupyter",
    "phys119": "https://phys119.phas.ubc.ca",
}
DEFAULT_SERVER = "open"

DEFAULT_LAB_NAMES = {
    "0": "Introduction to Jupyter Notebooks",
    "1": "Hooke's Law I",
    "2": "Hooke's Law II",
    "3": "The Pendulum I",
    "4": "The Pendulum II",
    "5": "Ohm's Law I",
    "6": "Ohm's Law II",
    "7": "RC Circuits I",
    "8": "RC Circuits II",
    "9": "Radiation Shielding I",
    "10": "Radiation Shielding II",
}


# ----------------------------------------------------------------------
# Dependency check
#
# Every Python import above is in the standard library, so there is nothing
# to pip-install. The one external requirement is the git executable.
# ----------------------------------------------------------------------

GIT_DOWNLOAD_URL = 'https://git-scm.com/downloads'


def _git_works():
    """True if git actually runs (macOS has a stub that exists but fails)."""
    if not shutil.which('git'):
        return False
    try:
        return subprocess.run(['git', '--version'], capture_output=True).returncode == 0
    except OSError:
        return False


def _git_install_commands():
    """Return the commands that install git here, or [] if none is known."""
    if sys.platform == 'win32':
        if shutil.which('winget'):
            return [['winget', 'install', '--id', 'Git.Git', '-e', '--source', 'winget']]
        return []

    if sys.platform == 'darwin':
        if shutil.which('brew'):
            return [['brew', 'install', 'git']]
        return [['xcode-select', '--install']]

    if os.geteuid() == 0:
        sudo = []
    elif shutil.which('sudo'):
        sudo = ['sudo']
    else:
        return []
    if shutil.which('apt-get'):
        return [sudo + ['apt-get', 'update'], sudo + ['apt-get', 'install', 'git']]
    if shutil.which('dnf'):
        return [sudo + ['dnf', 'install', 'git']]
    if shutil.which('pacman'):
        return [sudo + ['pacman', '-S', 'git']]
    if shutil.which('zypper'):
        return [sudo + ['zypper', 'install', 'git']]
    return []


def _add_windows_git_to_path():
    """Make a fresh Git for Windows install visible to this process.

    The installer updates PATH only for newly opened terminals.
    """
    for var, subdir in (
        ('ProgramFiles', 'Git'),
        ('LOCALAPPDATA', os.path.join('Programs', 'Git')),
    ):
        base = os.environ.get(var)
        if not base:
            continue
        cmd_dir = os.path.join(base, subdir, 'cmd')
        if os.path.isfile(os.path.join(cmd_dir, 'git.exe')):
            os.environ['PATH'] = cmd_dir + os.pathsep + os.environ.get('PATH', '')
            return


def ensure_git():
    """Check for git, offering to install it if missing. True if usable."""
    if _git_works():
        return True

    print("\nERROR: git is required but was not found.")
    commands = _git_install_commands()
    if not commands:
        print(f"Install it from {GIT_DOWNLOAD_URL}, then try again.")
        return False

    print("It can be installed with:\n")
    for cmd in commands:
        print(f"  {' '.join(cmd)}")
    try:
        answer = input("\nInstall git now? [y/N]: ").strip().lower()
    except EOFError:
        print("(no input available — not installing)")
        answer = ''
    if answer not in ('y', 'yes'):
        print(f"Install git (see {GIT_DOWNLOAD_URL}), then try again.")
        return False

    for cmd in commands:
        try:
            returncode = subprocess.run(cmd).returncode
        except OSError as e:
            print(f"Could not run {cmd[0]}: {e}")
            returncode = 1
        if returncode != 0:
            print(f"\nCommand failed: {' '.join(cmd)}")
            print(f"Install git manually from {GIT_DOWNLOAD_URL}, then try again.")
            return False

    if commands[0][0] == 'xcode-select':
        print("\nFinish the installation in the window that opened, then try again.")
        return False
    if sys.platform == 'win32':
        _add_windows_git_to_path()
    if not _git_works():
        print("\ngit was installed but is not on PATH yet.")
        print("Open a new terminal and try again.")
        return False
    print("\ngit is installed.")
    return True


class PHYS119Shifter:
    def __init__(self, config_file='phys119_config.json', server=None,
                 preview=False, auto=False, conflicts='skip', skip=()):
        self.config = self._load_config(config_file)
        self.total_labs = self.config.get('total_labs', 11)
        self.repo_url = self.config.get('repo_url', 'https://github.com/phys119/phys119')
        self.repo_name = self.repo_url.rstrip('/').split('/')[-1]
        self.staging_folder = f"{self.repo_name}_dev_temp"
        # preview: report only. auto: never ask; lists mean "all", confirmations
        # mean "no", and conflicts follow the `conflicts` setting.
        self.preview = preview
        self.auto = auto
        self.conflicts = conflicts
        self.skip = [name for name in skip if name]
        self.report = []  # (file, action, show staging link?)

        # --server wins over hub_url in the config file, which wins over the default.
        if server:
            self.hub_url = HUB_URLS[server]
        else:
            self.hub_url = self.config.get('hub_url', HUB_URLS[DEFAULT_SERVER]).rstrip('/')
        self.production_branch = self.config.get('current_branch', 'main')
        self.dev_branch = self.config.get('dev_branch', 'dev')
        self.archive_branch = self.config.get('archive_branch', 'archive')
        self.lab_names = self.config.get('lab_names', DEFAULT_LAB_NAMES)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_config(self, config_file):
        if os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def run_command(self, cmd, suppress_errors=False, timeout=None, cwd=None):
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, shell=True,
                timeout=timeout, cwd=cwd
            )
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(cmd, returncode=1, stdout='', stderr='timeout')
        if result.returncode != 0 and not suppress_errors:
            print(f"Error running: {cmd}")
            print(f"  {result.stderr.strip()}")
        return result

    def _git(self, *args):
        """Run git without a shell, so any file name is safe. Prints errors."""
        result = subprocess.run(
            ['git', '--literal-pathspecs', *args],
            capture_output=True, encoding='utf-8', errors='replace',
        )
        if result.returncode != 0:
            print(f"Error running: git {' '.join(args)}")
            print(f"  {result.stderr.strip()}")
        return result

    def _commit(self, message):
        """Commit what is staged. Callers must stop if this returns False:
        pushing after a failed commit would publish the wrong files."""
        if self._git('commit', '-m', message).returncode == 0:
            return True
        print("\nERROR: Could not save the change, so stopping here.")
        return False

    def _check_git_identity(self):
        name = self.run_command("git config user.name", suppress_errors=True)
        email = self.run_command("git config user.email", suppress_errors=True)
        if not name.stdout.strip() or not email.stdout.strip():
            print("\nERROR: Git identity is not configured.")
            print("Run these two commands first, then try again:\n")
            print('  git config --global user.name "Your Name"')
            print('  git config --global user.email "your@email.com"\n')
            print("Note: user.name is a display name for commits — it does not")
            print("need to match your GitHub username.")
            return False
        return True

    def _get_clone_url(self):
        if os.environ.get('GITHUB_ACTIONS') == 'true':
            return self.repo_url  # the workflow has already set up the login
        repo_path = self.repo_url.replace('https://github.com/', '').rstrip('/')
        ssh_url = f"git@github.com:{repo_path}.git"

        key_files = ['id_ed25519', 'id_rsa', 'id_ecdsa']
        ssh_dir = os.path.expanduser('~/.ssh')
        has_key = any(os.path.exists(os.path.join(ssh_dir, k)) for k in key_files)

        if has_key:
            print("SSH key found — testing GitHub connectivity...")
            test = self.run_command("ssh -T git@github.com", suppress_errors=True, timeout=10)
            if "successfully authenticated" in test.stderr:
                print("SSH authentication confirmed. Cloning via SSH.")
                return ssh_url
            else:
                print("SSH key exists but GitHub authentication failed.")
                print("Make sure the key is added at: GitHub → Settings → SSH and GPG keys")
                print("Falling back to HTTPS (you will need a Personal Access Token).")
        else:
            print("No SSH key found. Cloning via HTTPS.")
            print("You will need a GitHub Personal Access Token when prompted for a password.")

        return self.repo_url

    def _check_push_access(self):
        """Confirm we can push, before any work is done. Run inside the clone.

        Cloning a public repo needs no login, so bad credentials would
        otherwise surface only at the final push. The dry run logs in and
        checks write access but sends nothing; the branch it names is never
        created. It cannot detect branch protection rules.
        """
        print("\nChecking push access to GitHub...")

        # Over HTTPS with no credential helper, git asks for the token on every
        # push. Remember it in memory for 15 minutes so it is typed only once.
        # (git's cache helper is unavailable on Windows.)
        if sys.platform != 'win32':
            helper = self.run_command("git config credential.helper", suppress_errors=True)
            if not helper.stdout.strip():
                self.run_command('git config credential.helper "cache --timeout=900"')

        result = self.run_command(
            "git push --dry-run origin HEAD:refs/heads/deploy-labs-access-check"
        )
        if result.returncode == 0:
            print("  Push access confirmed.")
            return True

        print("\nERROR: Cannot push to GitHub. Nothing on GitHub was changed.")
        print("  - Over HTTPS, enter a Personal Access Token at the password prompt,")
        print("    not your GitHub password. Create one with the 'public_repo' scope")
        print("    ('repo' if the repository is private) at:")
        print("    https://github.com/settings/tokens")
        print("  - Or set up an SSH key (see README_deploy_labs.md).")
        print(f"  - Your account also needs write access to {self.repo_url}")
        return False

    def _repo_matches(self, remote_output):
        repo_path = self.repo_url.replace('https://github.com/', '').rstrip('/')
        return repo_path in remote_output

    def _last_commit_date(self, branch, path):
        """Return the last commit date (YYYY-MM-DD) for path on branch.

        Returns '?' if the date can't be determined (e.g. branch or path
        not present locally). Uses --date=short for broad git compatibility.
        """
        result = self.run_command(
            f'git log -1 --date=short --format=%cd {branch} -- "{path}"',
            suppress_errors=True,
        )
        date = result.stdout.strip() if result.returncode == 0 else ''
        return date or '?'

    def _confirm(self, question):
        """Ask a yes/no question. Anything but yes, or no input, means no."""
        if self.auto:
            print(f"{question} [y/N]: no (running without prompts)")
            return False
        try:
            answer = input(f"{question} [y/N]: ").strip().lower()
        except EOFError:
            print("(no input available — answering 'no')")
            return False
        return answer in ('y', 'yes')

    def _confirm_replace_main(self):
        """Used by `initialize` just before its force-push.

        Asks for confirmation if the new production branch would take down
        content that is live now, or discard versions of files that exist
        only on the published branch. Returns True if it is OK to push.
        """
        published = f"origin/{self.production_branch}"
        listing = self.run_command(f"git ls-tree --name-only {published}")
        diff = self.run_command(
            f"git -c core.quotepath=off diff --no-renames --name-only "
            f"--diff-filter=d {self.dev_branch}..{published}"
        )
        if listing.returncode != 0 or diff.returncode != 0:
            print(f"Could not compare with {published}. Stopping before any push to it.")
            return False

        lab_dirs = {f"Lab{n:02d}" for n in range(self.total_labs)} | {'phys119_packages'}
        taken_down = [
            d for d in listing.stdout.splitlines()
            if d in lab_dirs and not os.path.exists(d)
        ]
        # A version that dev's history already contains is not lost.
        discarded = []
        for path in diff.stdout.splitlines():
            blob = self._git('rev-parse', f"{published}:{path}")
            if blob.stdout.strip() not in self._file_versions(self.dev_branch, path):
                discarded.append(path)
        if not taken_down and not discarded:
            return True

        if taken_down:
            print(f"\nWARNING: These are live now and will be REMOVED from {self.production_branch}:")
            for d in taken_down:
                print(f"  {d}")
        if discarded:
            print(
                f"\nWARNING: The {self.production_branch} versions of these files were not "
                f"copied to {self.dev_branch} and will be LOST:"
            )
            for f in discarded:
                print(f"  {f}")
        if self._confirm(f"\nReplace {self.production_branch} anyway?"):
            return True
        print(f"Cancelled. {self.production_branch} was not changed.")
        return False

    def _file_versions(self, branch, path):
        """Return the ids of every version of path in the history of branch."""
        log = self._git(
            'log', '--full-history', '-m', '--no-renames', '--raw', '--no-abbrev',
            '--format=', branch, '--', path,
        )
        versions = set()
        for line in log.stdout.splitlines():
            if line.startswith(':'):
                versions.update(line.split()[2:4])  # before and after ids
        versions.discard('0' * 40)
        return versions

    def _plan_sync(self):
        """Compare the two branches and decide which way each file should go.

        If main's version of a file appears in dev's history, main is simply
        behind, so dev's version is the newer one (and vice versa). If neither
        or both is true, the versions diverged or one was put back to an older
        version, and a person has to choose. This does not rely on dates.

        docs/ and .github/ are ignored. Returns a dict of path lists, or None
        if the branches could not be compared.
        """
        diff = self._git(
            'diff', '--raw', '--no-abbrev', '--no-renames', '-z',
            self.dev_branch, self.production_branch, '--',
        )
        if diff.returncode != 0:
            return None
        plan = {'to_dev': [], 'to_main': [], 'conflict': [], 'main_only': [], 'dev_only': []}
        fields = diff.stdout.split('\0')
        for info, path in zip(fields[::2], fields[1::2]):
            if path.startswith(('docs/', '.github/')):
                continue
            _, _, dev_id, main_id, status = info.split()
            if status == 'A':
                plan['main_only'].append(path)
            elif status == 'D':
                plan['dev_only'].append(path)
            elif dev_id != main_id:
                main_is_behind = main_id in self._file_versions(self.dev_branch, path)
                dev_is_behind = dev_id in self._file_versions(self.production_branch, path)
                if main_is_behind == dev_is_behind:
                    plan['conflict'].append(path)
                else:
                    plan['to_main' if main_is_behind else 'to_dev'].append(path)
        return plan

    def _is_skipped(self, path):
        """True if path, or its file name, matches a --skip entry."""
        return any(
            fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path.split('/')[-1], pattern)
            for pattern in self.skip
        )

    def _dates(self, path):
        return (
            f"({self.production_branch}: {self._last_commit_date(self.production_branch, path)}, "
            f"{self.dev_branch}: {self._last_commit_date(self.dev_branch, path)})"
        )

    def _copy_files(self, source, target, files):
        """Copy files from one branch to the other, commit and push."""
        if not files:
            return True
        print(f"  Copying {len(files)} file(s) from {source} to {target}...")
        if self._git('checkout', target).returncode != 0:
            return False
        if self._git('checkout', source, '--', *files).returncode != 0:
            return False
        if self._git('commit', '-m', f"Sync changes from {source} into {target}").returncode != 0:
            return False
        if self._git('push', 'origin', target).returncode != 0:
            print(
                f"\nERROR: Could not push to {target}, so it was not changed. If someone "
                f"uploaded a file at the same time, just run this again."
            )
            return False
        return True

    def _sync_branches(self, update_main=True):
        """Make files that exist on both branches match.

        `sync` and `update` copy in both directions. `initialize` and
        `reset-dev` pass update_main=False because they are about to replace
        main, so only changes that dev lacks matter. Expects up-to-date local
        copies of both branches; leaves the production branch checked out.
        Returns False if anything failed and the caller should stop.
        """
        main, dev = self.production_branch, self.dev_branch
        plan = self._plan_sync()
        if plan is None:
            return False
        for key in plan:
            skipped = [f for f in plan[key] if self._is_skipped(f)]
            plan[key] = [f for f in plan[key] if f not in skipped]
            if key != 'dev_only':
                self.report += [(f, 'Skipped, as requested', False) for f in skipped]

        to_dev, to_main = plan['to_dev'], plan['to_main'] if update_main else []
        if to_dev or to_main:
            arrows = {f: f"{main} -> {dev}  {self._dates(f)}" for f in to_dev}
            arrows.update({f: f"{dev} -> {main}  {self._dates(f)}" for f in to_main})
            chosen = self._prompt_selection(
                sorted(arrows), header="Files to sync (newer version -> older version)",
                annotations=arrows,
            )
            to_dev = [f for f in to_dev if f in chosen]
            to_main = [f for f in to_main if f in chosen]
        else:
            print("  No one-sided changes to sync.")

        if plan['conflict']:
            print("\nThese files changed on both branches, so a person has to choose:")
        for f in plan['conflict']:
            print(f"  {f}  {self._dates(f)}")
            choice = self._choose_conflict()
            if choice == 'main':
                to_dev.append(f)
            elif choice == 'dev' and update_main:
                to_main.append(f)
            elif choice == 'skip':
                self.report.append((f, '**Changed on both branches: not copied**', True))

        if plan['main_only']:
            print(f"\nThese files are on {main} but not on {dev}:")
            if self.preview or self.auto:
                for f in plan['main_only']:
                    print(f"  {f}")
                    self.report.append((f, f"Only on `{main}`: not copied", False))
            else:
                to_dev += self._prompt_selection(
                    plan['main_only'], header=f"Files that can be copied to {dev}",
                    annotations={f: self._dates(f) for f in plan['main_only']},
                )

        verb = 'Would copy' if self.preview else 'Copied'
        if not self.preview:
            if not self._copy_files(main, dev, to_dev):
                return False
            if not self._copy_files(dev, main, to_main):
                return False
            if self._git('checkout', main).returncode != 0:
                return False
        self.report += [(f, f"{verb} `{main}` to `{dev}`", False) for f in to_dev]
        self.report += [(f, f"{verb} `{dev}` to `{main}`", True) for f in to_main]
        return True

    def _choose_conflict(self):
        """Return 'dev', 'main' or 'skip' for a file changed on both branches."""
        if self.preview or self.auto:
            print(f"    -> {'skipped' if self.conflicts == 'skip' else 'use ' + self.conflicts}")
            return self.conflicts
        while True:
            try:
                answer = input(
                    f"    Keep which version? [d]{self.dev_branch}, "
                    f"[m]{self.production_branch}, or [s]kip [s]: "
                ).strip().lower()
            except EOFError:
                print("(no input available — skipping)")
                return 'skip'
            if answer in ('', 's', 'skip'):
                return 'skip'
            if answer in ('d', 'dev'):
                return 'dev'
            if answer in ('m', 'main'):
                return 'main'

    def _finish_report(self):
        """Print the results, and add them to the GitHub Actions run page."""
        title = 'Preview: nothing was changed' if self.preview else 'Done'
        print(f"\n{'='*60}\n{title}\n{'='*60}")
        if not self.report:
            print("Nothing to do: everything already matches.")
        for f, action, _ in self.report:
            print(f"  {f}: {action.replace('`', '').replace('**', '')}")
        staged = [f for f, _, link in self.report if link and f.endswith('.ipynb')]
        if self.preview and staged:
            print(f"\nTest the {self.dev_branch} versions first (delete your "
                  f"{self.staging_folder} folder before opening these):")
            for f in staged:
                print(f"  {f}\n    {self._pull_link(f, staging=True)}")

        summary = os.environ.get('GITHUB_STEP_SUMMARY')
        if not summary:
            return
        lines = [f"## {title}", ""]
        if self.report:
            lines += [f"| File | Result | Test the `{self.dev_branch}` version |", "|---|---|---|"]
            for f, action, link in self.report:
                show = link and f.endswith('.ipynb')
                url = f"[Open]({self._pull_link(f, staging=True)})" if show else ""
                lines.append(f"| {f.replace('|', '&#124;')} | {action} | {url} |")
            lines += ["", f"Before opening a test link, delete the `{self.staging_folder}` "
                          "folder on the Jupyter server so you get fresh copies."]
        else:
            lines.append("Nothing to do: everything already matches.")
        if self.preview:
            lines += ["", "To make these changes, run the workflow again with **Apply**."]
        with open(summary, 'a', encoding='utf-8') as out:
            out.write('\n'.join(lines) + '\n')

    def _prompt_selection(self, items, header="Items to include", annotations=None):
        """Ask user which items to include. Returns a (possibly empty) list.

        If any item contains '/', items are displayed grouped by their
        top-level directory but numbered as a single flat list (good for
        file paths). Otherwise items are displayed flat (good for folder
        names). Accepts comma-separated indices and ranges (e.g. '1,3-5'),
        plus 'a'/'all' and 'n'/'none' shortcuts.

        annotations, if given, maps an item to a short string printed after
        it (e.g. last-modified dates) to help the user choose.
        """
        if not items:
            return []
        annotations = annotations or {}
        if self.preview or self.auto:
            print(f"\n{header}:")
            for item in items:
                print(f"  {item}  {annotations.get(item, '')}".rstrip())
            return list(items)
        print()
        print(f"{header}:")
        has_groups = any('/' in item for item in items)
        if has_groups:
            last_group = object()  # sentinel that matches nothing
            for i, item in enumerate(items, 1):
                group, _, sub = item.partition('/')
                if not sub:
                    # top-level file (no directory prefix)
                    group, sub = '', item
                if group != last_group:
                    print()
                    print(f"  {group}/" if group else "  (top level)")
                    last_group = group
                suffix = f"  {annotations[item]}" if item in annotations else ""
                print(f"    [{i}] {sub}{suffix}")
        else:
            for i, item in enumerate(items, 1):
                suffix = f"  {annotations[item]}" if item in annotations else ""
                print(f"  [{i}] {item}{suffix}")
        print()
        prompt = (
            "Approve [a]ll, [n]one, or comma-separated numbers/ranges "
            "(e.g. 1,3-5) [a]: "
        )
        while True:
            try:
                choice = input(prompt).strip().lower()
            except EOFError:
                # Non-interactive: default to all so existing automation keeps working
                print("(no input available — defaulting to 'all')")
                return list(items)
            if choice in ('', 'a', 'all'):
                return list(items)
            if choice in ('n', 'none'):
                return []
            try:
                indices = self._parse_index_selection(choice, len(items))
                return [items[i - 1] for i in indices]
            except ValueError as e:
                print(f"Invalid selection ({e}). Try again.")

    def _parse_index_selection(self, text, max_index):
        """Parse 'a,b-c' style input into an ordered list of 1-based indices."""
        selected = []
        for token in text.split(','):
            token = token.strip()
            if not token:
                continue
            if '-' in token:
                lo_str, hi_str = token.split('-', 1)
                lo, hi = int(lo_str), int(hi_str)
                if lo > hi:
                    raise ValueError(f"range '{token}' is reversed")
                rng = range(lo, hi + 1)
            else:
                rng = [int(token)]
            for n in rng:
                if not (1 <= n <= max_index):
                    raise ValueError(f"{n} is out of range 1-{max_index}")
                if n not in selected:
                    selected.append(n)
        if not selected:
            raise ValueError("no numbers provided")
        return selected

    def _pull_link(self, path='', staging=False):
        """Build an nbgitpuller link to the repo root, or to path within it.

        A staging link pulls the dev branch into its own temporary folder, so
        the teaching team can test it without touching the student folder.
        """
        folder = self.staging_folder if staging else self.repo_name
        branch = self.dev_branch if staging else self.production_branch
        target = f"&targetPath={quote(folder, safe='')}" if staging else ""
        urlpath = quote(f"lab/tree/{folder}", safe='')
        if path:
            urlpath += '/' + quote(path)
        return (
            f"{self.hub_url}/hub/user-redirect/git-pull"
            f"?repo={quote(self.repo_url, safe='')}"
            f"&branch={quote(branch, safe='')}{target}"
            f"&urlpath={urlpath}"
        )

    def _show_deployed_links(self, max_lab):
        print(f"\n{'='*60}")
        print("NBGITPULLER LINKS")
        print(f"{'='*60}\n")

        print(f"All current labs:")
        print(f"{self._pull_link()}\n")

        for lab_num in range(max_lab + 1):
            lab_dir = f"Lab{lab_num:02d}"
            lab_name = self.lab_names.get(str(lab_num), f"Lab {lab_num}")
            print(f"Lab{lab_num:02d} — {lab_name}:")

            # Pick up every .ipynb at the top level of the lab dir
            # (LabXX.ipynb, PrelabXX.ipynb, LabXX-catchup.ipynb, etc.).
            notebooks = []
            if os.path.isdir(lab_dir):
                notebooks = sorted(
                    f for f in os.listdir(lab_dir) if f.endswith('.ipynb')
                )

            # Headline LabXX.ipynb first (if present); fall back to its
            # implied path so we still print a link for empty/missing dirs.
            headline = f"Lab{lab_num:02d}.ipynb"
            if headline in notebooks:
                notebooks.remove(headline)
                notebooks.insert(0, headline)
            elif not notebooks:
                notebooks = [headline]

            for nb in notebooks:
                print(self._pull_link(f"{lab_dir}/{nb}"))

            print()

        print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def initialize(self, max_lab, include_packages=False):
        """Force-reset origin/main to Lab00–LabNN sourced from origin/dev."""
        if not ensure_git() or not self._check_git_identity():
            return False

        print(f"\n{'='*60}")
        print("INITIALIZING DEPLOYMENT")
        print(f"{'='*60}")
        print(f"Production branch : {self.production_branch}")
        print(f"Source branch     : {self.dev_branch}")
        print(f"Content           : Lab00 through Lab{max_lab:02d}")
        print(f"{'='*60}\n")

        clone_url = self._get_clone_url()
        orig_dir = os.getcwd()
        tmp_dir = tempfile.mkdtemp(prefix='deploy_labs_')
        print(f"Working in temp clone: {tmp_dir}")

        try:
            print(f"\nStep 1: Cloning repo...")
            result = self.run_command(f"git clone {clone_url} {self.repo_name}", cwd=tmp_dir)
            if result.returncode != 0:
                print("Clone failed. Check your GitHub credentials and network access.")
                return False

            clone_dir = os.path.join(tmp_dir, self.repo_name)
            os.chdir(clone_dir)

            if not self._check_push_access():
                return False

            print(f"\nStep 2: Updating {self.dev_branch} branch...")
            self.run_command(f"git checkout {self.dev_branch}")
            self.run_command(f"git pull origin {self.dev_branch}")

            # Same interactive sync as `update`, so fixes made on main are kept.
            print(
                f"\nStep 3: Syncing {self.production_branch} changes back to "
                f"{self.dev_branch} (docs/ excluded)..."
            )
            remote_main = self.run_command(
                f"git ls-remote --heads origin {self.production_branch}", suppress_errors=True
            )
            main_exists = bool(remote_main.stdout.strip())
            if main_exists:
                if self.run_command(f"git checkout {self.production_branch}").returncode != 0:
                    return False
                if not self._sync_branches(update_main=False):
                    return False
                if self.run_command(f"git checkout {self.dev_branch}").returncode != 0:
                    return False
            else:
                print(f"  No existing {self.production_branch} branch found — skipping sync.")

            print(f"\nStep 4: Creating fresh {self.production_branch} branch from {self.dev_branch}...")
            self.run_command(f"git branch -D {self.production_branch}", suppress_errors=True)
            self.run_command(f"git checkout -b {self.production_branch}")

            print(f"\nStep 5: Choosing folders to remove from {self.production_branch}...")
            candidates = []
            for future_lab in range(max_lab + 1, self.total_labs):
                lab_dir = f"Lab{future_lab:02d}"
                if os.path.exists(lab_dir):
                    candidates.append(lab_dir)
            if not include_packages and os.path.exists('phys119_packages'):
                candidates.append('phys119_packages')

            if not candidates:
                print("  Nothing to remove.")
                items_to_remove = []
            else:
                items_to_remove = self._prompt_selection(
                    candidates,
                    header=(
                        f"Folders that can be removed from {self.production_branch} "
                        f"(they remain on {self.dev_branch})"
                    ),
                )
                for item in items_to_remove:
                    print(f"  Removing {item}")
                    if self._git('rm', '-rf', item).returncode != 0:
                        return False
                kept = [c for c in candidates if c not in items_to_remove]
                for item in kept:
                    print(f"  Keeping {item} (not selected)")
                if items_to_remove:
                    if not self._commit(f"Initialize deployment: Labs 0-{max_lab}"):
                        return False

            # The GitHub buttons live on dev only; students don't need them.
            if os.path.exists('.github'):
                if self._git('rm', '-rf', '.github').returncode != 0:
                    return False
                if not self._commit("Leave .github out of the student branch"):
                    return False

            if main_exists and not self._confirm_replace_main():
                return False

            print(f"\nStep 6: Force-pushing {self.production_branch} to remote...")
            result = self.run_command(f"git push --force -u origin {self.production_branch}")
            if result.returncode != 0:
                return False

            print(f"\n{'='*60}")
            print(f"SUCCESS! Deployment initialized with Labs 0-{max_lab}")
            print(f"{'='*60}")
            self._show_deployed_links(max_lab)
            return True

        finally:
            os.chdir(orig_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Temp clone removed.")

    def sync(self):
        """Two-way sync of files that exist on both branches. Releases nothing new."""
        if not ensure_git() or not (self.preview or self._check_git_identity()):
            return False
        clone_url = self._get_clone_url()
        orig_dir = os.getcwd()
        tmp_dir = tempfile.mkdtemp(prefix='deploy_labs_')
        try:
            print("\nCloning repo...")
            result = self.run_command(f"git clone {clone_url} {self.repo_name}", cwd=tmp_dir)
            if result.returncode != 0:
                print("Clone failed. Check your GitHub credentials and network access.")
                return False
            os.chdir(os.path.join(tmp_dir, self.repo_name))
            if not self.preview and not self._check_push_access():
                return False
            for branch in (self.dev_branch, self.production_branch):
                if self._git('checkout', branch).returncode != 0:
                    return False

            print(f"\nComparing {self.dev_branch} and {self.production_branch} (docs/ excluded)...")
            if not self._sync_branches():
                return False
            self._finish_report()
            return True
        finally:
            os.chdir(orig_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def update(self, new_max_lab, include_packages=False):
        """Sync both branches, then add labs missing from origin/main up through LabNN."""
        if not ensure_git() or not (self.preview or self._check_git_identity()):
            return False

        print(f"\n{'='*60}")
        print("UPDATING DEPLOYMENT")
        print(f"{'='*60}")
        print(f"Production branch : {self.production_branch}")
        print(f"Source branch     : {self.dev_branch}")
        print(f"Target            : Labs 0 through Lab{new_max_lab:02d}")
        print(f"{'='*60}\n")

        clone_url = self._get_clone_url()
        orig_dir = os.getcwd()
        tmp_dir = tempfile.mkdtemp(prefix='deploy_labs_')
        print(f"Working in temp clone: {tmp_dir}")

        try:
            print(f"\nStep 1: Cloning repo...")
            result = self.run_command(f"git clone {clone_url} {self.repo_name}", cwd=tmp_dir)
            if result.returncode != 0:
                print("Clone failed. Check your GitHub credentials and network access.")
                return False

            clone_dir = os.path.join(tmp_dir, self.repo_name)
            os.chdir(clone_dir)

            if not self.preview and not self._check_push_access():
                return False

            print(f"\nStep 2: Updating {self.dev_branch} branch...")
            self.run_command(f"git checkout {self.dev_branch}")
            self.run_command(f"git pull origin {self.dev_branch}")

            print(f"\nStep 3: Switching to {self.production_branch} branch...")
            result = self.run_command(f"git checkout {self.production_branch}")
            if result.returncode != 0:
                print(f"\nERROR: Branch '{self.production_branch}' doesn't exist on remote.")
                print("Run 'initialize' first.")
                return False
            self.run_command(f"git pull origin {self.production_branch}")

            # Labs above new_max_lab come off main, so ask before changing anything.
            items_to_remove = [
                f"Lab{n:02d}" for n in range(new_max_lab + 1, self.total_labs)
                if os.path.exists(f"Lab{n:02d}")
            ]
            if items_to_remove:
                print(
                    f"\nWARNING: These labs are live now, but are above "
                    f"Lab{new_max_lab:02d} and will be REMOVED from {self.production_branch}:"
                )
                for item in items_to_remove:
                    print(f"  {item}")
                if self.preview:
                    self.report += [(d, '**Live now: would be taken down**', False) for d in items_to_remove]
                    if os.environ.get('GITHUB_ACTIONS') == 'true':
                        print("Apply will refuse to do this. Pick a higher number.")
                elif not self._confirm("Remove them?"):
                    print("Cancelled. Nothing was changed.")
                    if os.environ.get('GITHUB_ACTIONS') == 'true':
                        print(
                            f"::error::Stopped, nothing was changed. This would take down "
                            f"{', '.join(items_to_remove)}. Pick a higher lab number."
                        )
                    return False

            print(
                f"\nStep 4: Syncing files that are on both {self.production_branch} "
                f"and {self.dev_branch} (docs/ excluded)..."
            )
            if not self._sync_branches():
                return False

            print(f"\nStep 5: Identifying missing files from {self.dev_branch}...")
            scan_paths = [f"Lab{n:02d}" for n in range(new_max_lab + 1)]
            if include_packages:
                scan_paths.append('phys119_packages')

            candidates = []
            for path in scan_paths:
                listing = self.run_command(
                    f"git -c core.quotepath=off ls-tree -r --name-only {self.dev_branch} -- {path}",
                    suppress_errors=True,
                )
                if listing.returncode != 0 or not listing.stdout.strip():
                    # Path doesn't exist on dev — nothing to compare.
                    continue
                dev_files = [f for f in listing.stdout.strip().split('\n') if f]
                missing = [f for f in dev_files if not os.path.exists(f)]
                if missing:
                    candidates.extend(missing)
                else:
                    print(f"  {path} already fully on {self.production_branch} — skipping")

            self.report += [
                (f, 'Skipped, as requested', False) for f in candidates if self._is_skipped(f)
            ]
            candidates = [f for f in candidates if not self._is_skipped(f)]
            if self.preview:
                self._prompt_selection(candidates, header="Missing files that would be added")
                self.report += [
                    (f, '**Would be added to a folder that is already live**'
                     if os.path.isdir(f.split('/')[0])
                     else f"Would be released to `{self.production_branch}`", True)
                    for f in candidates
                ]
                self._finish_report()
                return True

            if not candidates:
                print(f"  No missing files detected.")
                items_to_add = []
            else:
                items_to_add = self._prompt_selection(
                    candidates,
                    header="Missing files that can be added",
                )
                for item in items_to_add:
                    print(f"  Restoring {item} from {self.dev_branch}")
                    if self._git('checkout', self.dev_branch, '--', item).returncode != 0:
                        return False
                skipped_count = len(candidates) - len(items_to_add)
                if skipped_count:
                    print(f"  Skipped {skipped_count} file(s) not selected")

            print(f"\nStep 6: Removing labs beyond Lab{new_max_lab:02d}...")
            if not items_to_remove:
                print("  None to remove.")
            for item in items_to_remove:
                print(f"  Removing {item}")
                if self._git('rm', '-rf', item).returncode != 0:
                    return False

            if items_to_add or items_to_remove:
                for item in items_to_add:
                    self.report.append((item, f"Released to `{self.production_branch}`", True))
                if not self._commit(f"Updated to include Labs 0-{new_max_lab}"):
                    return False
                print(f"\nStep 7: Pushing to remote...")
                result = self.run_command(f"git push origin {self.production_branch}")
                if result.returncode != 0:
                    return False
            else:
                print(f"\n  No changes needed — {self.production_branch} already has Labs 0-{new_max_lab}.")

            print(f"\n{'='*60}")
            print(f"SUCCESS! Now deployed: Labs 0-{new_max_lab}")
            print(f"{'='*60}")
            self._finish_report()
            self._show_deployed_links(new_max_lab)
            return True

        finally:
            os.chdir(orig_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Temp clone removed.")

    def _sanitize_archive_name(self, name):
        """Normalize a user-supplied archive folder name.

        Trims whitespace, converts backslashes to forward slashes, strips
        leading/trailing slashes, and collapses internal whitespace runs to
        single underscores so the name is safe as a git path prefix.
        """
        name = name.strip().replace('\\', '/').strip('/')
        return '_'.join(name.split())

    def _resolve_archive_name(self, term_name):
        """Decide the archive folder name, or None to skip archiving.

        If term_name is given (from the command line), use it. Otherwise ask
        whether to archive and, if so, for a folder name. Non-interactive
        stdin skips archiving.
        """
        if term_name is not None:
            name = self._sanitize_archive_name(term_name)
            if not name or '..' in name:
                print(f"  Invalid archive name '{term_name}' — skipping archive.")
                return None
            return name

        try:
            answer = input(
                f"\nArchive the merged {self.dev_branch} branch into the "
                f"'{self.archive_branch}' branch? [Y/n]: "
            ).strip().lower()
        except EOFError:
            print("(no input available — skipping archive)")
            return None
        if answer in ('n', 'no'):
            return None

        while True:
            try:
                raw = input(
                    "Folder name for this term's archive (e.g. 2025W2): "
                )
            except EOFError:
                print("(no input available — skipping archive)")
                return None
            name = self._sanitize_archive_name(raw)
            if name and '..' not in name:
                return name
            print("  Please enter a valid non-empty name.")

    def _archive_dev(self, term_name):
        """Snapshot the full dev tree into <term_name>/ on the archive branch.

        Reads the current dev tree into a new top-level folder on the archive
        branch using `git read-tree --prefix`, so the archive holds the real
        file structure (not a zip). Creates the archive branch as an orphan
        if it doesn't exist yet. Returns True on success (including when the
        folder already exists and is left untouched), False on failure.
        """
        ab = self.archive_branch
        remote = self.run_command(
            f"git ls-remote --heads origin {ab}", suppress_errors=True
        )
        if remote.stdout.strip():
            co = self.run_command(f"git checkout {ab}", suppress_errors=True)
            if co.returncode != 0:
                co = self.run_command(
                    f"git checkout -b {ab} origin/{ab}", suppress_errors=True
                )
                if co.returncode != 0:
                    print(f"  Could not check out the {ab} branch.")
                    return False
            self.run_command(f"git pull origin {ab}", suppress_errors=True)
            existing = self.run_command(
                f'git ls-tree -r --name-only HEAD -- "{term_name}/"',
                suppress_errors=True,
            )
            if existing.stdout.strip():
                print(
                    f"  '{term_name}/' already exists on {ab} — "
                    f"leaving it unchanged."
                )
                return True
        else:
            print(f"  Creating a new {ab} branch.")
            orphan = self.run_command(f"git checkout --orphan {ab}")
            if orphan.returncode != 0:
                print(f"  Could not create the {ab} branch.")
                return False
            # Drop the files inherited from the previous branch so the archive
            # branch starts empty before we add the first term folder.
            self.run_command("git rm -rf .", suppress_errors=True)

        read = self.run_command(
            f'git read-tree --prefix="{term_name}/" -u {self.dev_branch}'
        )
        if read.returncode != 0:
            print(f"  Failed to stage {self.dev_branch} into {term_name}/.")
            return False
        if not self._commit(f"Archive {self.dev_branch} as {term_name}"):
            return False
        push = self.run_command(f"git push origin {ab}")
        if push.returncode != 0:
            return False
        print(f"  Archived {self.dev_branch} into {term_name}/ on {ab} and pushed.")
        return True

    def reset_dev(self, term_name=None):
        """End-of-semester teardown.

        Uses the same interactive difference check as `update` to push
        everything on the production branch back into dev, snapshots the
        merged dev tree into a per-term folder on the archive branch, then
        empties the production branch completely (a commit that removes all
        files, force-pushed). Asks for confirmation before archiving and emptying.

        term_name is the archive folder name. If None, the user is asked
        whether to archive and, if so, for a name.
        """
        if not ensure_git() or not self._check_git_identity():
            return False

        print(f"\n{'='*60}")
        print("RESET-DEV (END-OF-SEMESTER TEARDOWN)")
        print(f"{'='*60}")
        print(f"Production branch : {self.production_branch}")
        print(f"Dev branch        : {self.dev_branch}")
        print(f"Archive branch    : {self.archive_branch}")
        print(
            f"Action            : sync {self.production_branch} -> "
            f"{self.dev_branch}, archive {self.dev_branch}, then empty "
            f"{self.production_branch}"
        )
        print(f"{'='*60}\n")

        clone_url = self._get_clone_url()
        orig_dir = os.getcwd()
        tmp_dir = tempfile.mkdtemp(prefix='deploy_labs_')
        print(f"Working in temp clone: {tmp_dir}")

        try:
            print(f"\nStep 1: Cloning repo...")
            result = self.run_command(f"git clone {clone_url} {self.repo_name}", cwd=tmp_dir)
            if result.returncode != 0:
                print("Clone failed. Check your GitHub credentials and network access.")
                return False

            clone_dir = os.path.join(tmp_dir, self.repo_name)
            os.chdir(clone_dir)

            if not self._check_push_access():
                return False

            print(f"\nStep 2: Updating {self.dev_branch} branch...")
            self.run_command(f"git checkout {self.dev_branch}")
            self.run_command(f"git pull origin {self.dev_branch}")

            print(f"\nStep 3: Switching to {self.production_branch} branch...")
            result = self.run_command(f"git checkout {self.production_branch}")
            if result.returncode != 0:
                print(f"\nERROR: Branch '{self.production_branch}' doesn't exist on remote.")
                print(f"Nothing to reset from — {self.production_branch} is already absent.")
                return False
            self.run_command(f"git pull origin {self.production_branch}")

            print(
                f"\nStep 4: Syncing {self.production_branch} content back into "
                f"{self.dev_branch} (docs/ excluded)..."
            )
            if not self._sync_branches(update_main=False):
                return False

            # Resolve the archive folder name (CLI arg, or prompt) up front so
            # we don't empty main if the user then decides to archive.
            archive_name = self._resolve_archive_name(term_name)

            # Ask before archiving, not after: an existing term folder is never
            # updated, so cancelling later would leave a stale archive behind.
            live = [
                f"Lab{n:02d}" for n in range(self.total_labs)
                if os.path.exists(f"Lab{n:02d}")
            ]
            print(f"\nWARNING: This will REMOVE everything from {self.production_branch}.")
            print(f"  Live labs : {', '.join(live) or 'none'}")
            if archive_name:
                print(f"  Archive   : '{archive_name}/' on the {self.archive_branch} branch")
            else:
                print("  Archive   : NONE - this term will not be archived")
            if not self._confirm(f"Empty {self.production_branch}?"):
                print(f"Cancelled. {self.production_branch} was not changed and nothing was archived.")
                return False
            if archive_name:
                print(
                    f"\nStep 5: Archiving {self.dev_branch} into "
                    f"'{archive_name}/' on the {self.archive_branch} branch..."
                )
                if not self._archive_dev(archive_name):
                    print(
                        f"  Archive failed — aborting before emptying "
                        f"{self.production_branch} so nothing is lost."
                    )
                    return False
            else:
                print(f"\nStep 5: Skipping archive (none requested).")

            print(f"\nStep 6: Emptying {self.production_branch} branch...")
            if self._git('checkout', self.production_branch).returncode != 0:
                return False
            self.run_command("git rm -r -f .", suppress_errors=True)
            staged = self.run_command('git diff --cached --name-only', suppress_errors=True)
            if staged.stdout.strip():
                if not self._commit(
                    f"Empty {self.production_branch} branch (reset-dev / end of semester)"
                ):
                    return False
                push = self.run_command(f"git push --force origin {self.production_branch}")
                if push.returncode != 0:
                    return False
                print(f"  {self.production_branch} is now empty and force-pushed.")
            else:
                print(f"  {self.production_branch} was already empty — nothing to push.")

            print(f"\n{'='*60}")
            print(
                f"SUCCESS! {self.dev_branch} synced from {self.production_branch}, "
                f"and {self.production_branch} emptied."
            )
            if archive_name:
                print(
                    f"Archived {self.dev_branch} as '{archive_name}/' on "
                    f"the {self.archive_branch} branch."
                )
            print(f"{'='*60}")
            print(
                f"Run 'python deploy_labs.py initialize <max_lab>' to start "
                f"the next semester.\n"
            )
            return True

        finally:
            os.chdir(orig_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Temp clone removed.")

    def status(self):
        """Show what is currently deployed on origin/main and print links."""
        if not ensure_git():
            return False

        clone_url = self._get_clone_url()
        orig_dir = os.getcwd()
        tmp_dir = tempfile.mkdtemp(prefix='deploy_labs_')

        try:
            result = self.run_command(f"git clone {clone_url} {self.repo_name}", cwd=tmp_dir)
            if result.returncode != 0:
                print("Clone failed. Check your GitHub credentials and network access.")
                return False

            clone_dir = os.path.join(tmp_dir, self.repo_name)
            os.chdir(clone_dir)

            remote_main = self.run_command(
                f"git ls-remote --heads origin {self.production_branch}", suppress_errors=True
            )
            if not remote_main.stdout.strip():
                print(f"\nStatus: NOT INITIALIZED")
                print(f"Branch '{self.production_branch}' does not exist on remote.")
                print(f"\nRun: python deploy_labs.py initialize <max_lab>")
                return True

            self.run_command(f"git checkout {self.production_branch}")
            self.run_command(f"git pull origin {self.production_branch}")

            deployed_labs = []
            max_deployed = -1
            for i in range(self.total_labs):
                lab_dir = f"Lab{i:02d}"
                if os.path.exists(lab_dir):
                    deployed_labs.append(lab_dir)
                    max_deployed = i

            has_packages = os.path.exists('phys119_packages')

            print(f"\n{'='*60}")
            print("DEPLOYMENT STATUS")
            print(f"{'='*60}")
            print(f"Production branch : {self.production_branch}")
            print(f"Deployed labs     : {len(deployed_labs)}")
            for lab in deployed_labs:
                print(f"  {lab}")
            print(f"phys119_packages  : {'present' if has_packages else 'not present'}")
            print(f"{'='*60}")

            if max_deployed >= 0:
                self._show_deployed_links(max_deployed)

            return True

        finally:
            os.chdir(orig_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def link(self, lab_num=None, staging=False):
        """Print nbgitpuller link(s). No clone needed — pure URL construction."""
        kind = f"Staging link ({self.dev_branch} branch)" if staging else "Link"
        if lab_num is not None:
            lab_dir = f"Lab{lab_num:02d}"
            lab_name = self.lab_names.get(str(lab_num), f"Lab {lab_num}")
            print(f"\n{kind} to {lab_name} ({lab_dir}):")
            print(self._pull_link(f"{lab_dir}/{lab_dir}.ipynb", staging) + "\n")
        else:
            print(f"\n{kind} to all current labs:")
            print(self._pull_link(staging=staging) + "\n")
        if staging:
            print(f"Delete your {self.staging_folder} folder before opening this again,")
            print("so that you get fresh copies.\n")


def print_usage():
    print("""
PHYS119 Lab Deployment Tool (Stateless)
========================================

Usage: python deploy_labs.py <command> [options]

Commands:
  initialize <max_lab> [--packages]    (alias: init)
                         Reset origin/main to Lab00 through <max_lab> (force push)
                         Add --packages to also include phys119_packages on main
                         Example: python deploy_labs.py initialize 0
                         Example: python deploy_labs.py init 1 --packages

  update <max_lab> [--packages]        (alias: just the number)
                         Add missing labs up through <max_lab> to origin/main
                         Already-deployed labs are not modified.
                         Add --packages to also add phys119_packages if not yet on main
                         Example: python deploy_labs.py update 2
                         Example: python deploy_labs.py 2
                         Example: python deploy_labs.py 1 --packages

  reset-dev [term_name]  End-of-semester teardown: sync everything on
                         origin/main back into dev (same interactive
                         difference check as update), archive the merged dev
                         tree into a per-term folder on the 'archive' branch,
                         then empty origin/main completely (force push).
                         Pass term_name to name the archive folder; omit it
                         to be prompted whether to archive and what to call it.
                         Example: python deploy_labs.py reset-dev 2025W2
                         Example: python deploy_labs.py reset-dev

  status                 Show what is currently deployed and print links
                         Example: python deploy_labs.py status

  sync                   Make files that are on both dev and main match, copying
                         the newer version whichever way is needed. Releases
                         nothing new. Asks about files changed on both.
                         Example: python deploy_labs.py sync --preview

  link [lab_num] [--dev] Print nbgitpuller link(s). With --dev, the link pulls the
                         dev branch into a separate phys119_dev_temp folder
                         Example: python deploy_labs.py link 1
                         Example: python deploy_labs.py link   (all labs)

Options for sync and update:
  --preview              Show what would happen without changing anything
  --apply                Never ask: do everything listed, but never take labs down
  --conflicts <choice>   With --preview or --apply, what to do with files changed
                         on both branches: skip (default), dev or main
  --skip "<names>"       Leave these files alone (comma-separated, * allowed)

Option for any command that prints links:
  --server <name>        Jupyter server the links point to:
                           open     https://open.jupyter.ubc.ca (default)
                           phys119  https://phys119.phas.ubc.ca
                         Example: python deploy_labs.py link 1 --server phys119

Week-by-week workflow:
  python deploy_labs.py init 1   # start of semester: Lab00 + Lab01
  python deploy_labs.py 2        # week 2: add Lab02
  python deploy_labs.py 3        # week 3: add Lab03
  ...

This script clones the repo into a temporary directory for each operation
and deletes it when done — no persistent working directory required.

Optional: place phys119_config.json in the same directory to override
the repo URL, hub URL, or lab names.
""")


def _pop_flag(argv, name):
    """Remove a flag such as --preview from argv; return True if it was there."""
    found = name in argv
    argv[:] = [a for a in argv if a != name]
    return found


def _pop_value(argv, name, choices=None):
    """Remove NAME VALUE (or NAME=VALUE) from argv; return VALUE or None."""
    value = None
    i = 1
    while i < len(argv):
        if argv[i] == name:
            value = argv[i + 1] if i + 1 < len(argv) else ''
            del argv[i:i + 2]
        elif argv[i].startswith(name + '='):
            value = argv[i].split('=', 1)[1]
            del argv[i]
        else:
            i += 1
    if value is not None and choices:
        value = value.lower()
        if value not in choices:
            print(f"ERROR: {name} must be one of: {', '.join(choices)}")
            sys.exit(1)
    return value


def main():
    argv = sys.argv
    server = _pop_value(argv, '--server', HUB_URLS)
    conflicts = _pop_value(argv, '--conflicts', ('skip', 'dev', 'main'))
    skip = _pop_value(argv, '--skip')
    preview = _pop_flag(argv, '--preview')
    apply = _pop_flag(argv, '--apply')
    staging = _pop_flag(argv, '--dev')
    include_packages = _pop_flag(argv, '--packages')

    if len(argv) < 2:
        print_usage()
        sys.exit(1)
    command = argv[1].lower()

    # Stop on anything unexpected: a mistyped --preview must not run for real.
    unknown = [a for a in argv[1:] if a.startswith('-')]
    if unknown:
        print(f"ERROR: Unknown option: {' '.join(unknown)}")
        sys.exit(1)
    if (preview or apply or conflicts or skip) and not (
        command in ('sync', 'update') or command.isdigit()
    ):
        print("ERROR: --preview, --apply, --conflicts and --skip only work with sync and update.")
        sys.exit(1)
    if conflicts and not (preview or apply):
        print("ERROR: --conflicts needs --preview or --apply. Without them, you are asked per file.")
        sys.exit(1)
    if preview and apply:
        print("ERROR: Use either --preview or --apply, not both.")
        sys.exit(1)
    if staging and command != 'link':
        print("ERROR: --dev only works with link.")
        sys.exit(1)

    # Load config from same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'phys119_config.json')
    shifter = PHYS119Shifter(
        config_file=config_path, server=server, preview=preview, auto=apply,
        conflicts=conflicts or 'skip',
        skip=[name.strip() for name in (skip or '').split(',')],
    )
    ok = True

    if command in ('initialize', 'init'):
        if len(sys.argv) < 3:
            print("ERROR: Specify the max lab number.")
            print("Example: python deploy_labs.py initialize 1")
            sys.exit(1)
        ok = shifter.initialize(int(sys.argv[2]), include_packages=include_packages)

    elif command == 'update':
        if len(sys.argv) < 3:
            print("ERROR: Specify the max lab number.")
            print("Example: python deploy_labs.py update 2")
            sys.exit(1)
        ok = shifter.update(int(sys.argv[2]), include_packages=include_packages)

    elif command == 'sync':
        ok = shifter.sync()

    elif command.isdigit():
        ok = shifter.update(int(command), include_packages=include_packages)

    elif command in ('reset-dev', 'reset_dev'):
        term_name = None
        if len(sys.argv) >= 3:
            term_name = sys.argv[2]
        ok = shifter.reset_dev(term_name=term_name)

    elif command == 'status':
        ok = shifter.status()

    elif command == 'link':
        lab_num = int(sys.argv[2]) if len(sys.argv) >= 3 else None
        shifter.link(lab_num, staging=staging)

    else:
        print(f"ERROR: Unknown command '{command}'")
        print_usage()
        sys.exit(1)

    if ok is False:
        sys.exit(1)  # so GitHub Actions marks the run as failed


if __name__ == '__main__':
    main()
