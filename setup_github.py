#!/usr/bin/env python3
"""Creates labels, weekly milestones and one issue per role per week on GitHub.

Usage:
  python setup_github.py --repo OWNER/REPO --start 2026-MM-DD --dry-run
  python setup_github.py --repo OWNER/REPO --start 2026-MM-DD

Sprint mode (short deadlines every 2-3 days, working pipeline by 6 Dec).
Release ONE sprint at a time (S1 now, S2 on 1 Dec, S3 on 3 Dec):
  python setup_github.py --repo OWNER/REPO --start 2026-10-26 --tasks sprint_tasks.csv --sprint S1 [--reset]

Wipe everything and start over, then recreate (one command):
  python setup_github.py --repo OWNER/REPO --start 2026-10-26 --from-week 3 --to-week 4 \\
      --catchup-until 4 --catchup-due 2026-11-25 --reset

Release ONE week at a time (run each Monday):
  python setup_github.py --repo OWNER/REPO --start 2026-10-26 --from-week 5 --to-week 5

Starting mid-semester (e.g. we are in Week 4):
  python setup_github.py --repo OWNER/REPO --start 2026-10-26 \\
      --from-week 3 --catchup-until 4 --catchup-due 2026-11-25

--start is the Monday of Week 1 of the semester.
Requires the GitHub CLI (gh) logged in:  gh auth login
Fill in roles.csv (member, github_username) first. Rows with no username
are created unassigned, so you can assign them later.
"""
import argparse, csv, subprocess, time
from datetime import date, timedelta

MILESTONES = {
    3: "Week 3: Topic approval and dataset",
    4: "Week 4", 5: "Week 5", 6: "Week 6",
    7: "Week 7: Working first pipeline",
    8: "Week 8", 9: "Week 9", 10: "Week 10",
    11: "Week 11: Results with evaluation",
    12: "Week 12: Polish and rehearsal",
    13: "Week 13: Presentation",
}
COLORS = ["1f77b4","ff7f0e","2ca02c","d62728","9467bd","8c564b",
          "e377c2","7f7f7f","bcbd22","17becf","0b6e4f"]

def run(cmd, dry):
    if dry:
        print("DRY:", " ".join(f'"{c}"' if " " in c else c for c in cmd)[:230])
        return ""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and "already exists" not in r.stderr and "already_exists" not in r.stdout:
        print("WARN:", r.stderr.strip()[:200])
    return r.stdout

def read(cmd):
    """Run a read-only command even in dry-run mode."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout
    except FileNotFoundError:
        return ""

def reset(repo, dry, assume_yes):
    issues = read(["gh","issue","list","-R",repo,"--state","all","--limit","1000",
                   "--json","number","-q",".[].number"]).split()
    miles = read(["gh","api",f"repos/{repo}/milestones?state=all&per_page=100",
                  "-q",".[].number"]).split()
    print(f"RESET: found {len(issues)} issues and {len(miles)} milestones in {repo}")
    if dry:
        print("DRY: would delete all of them first.")
        return
    if not assume_yes and input("Type DELETE to erase them and start fresh: ").strip() != "DELETE":
        raise SystemExit("Cancelled. Nothing was deleted.")
    for n in issues:
        run(["gh","issue","delete",n,"-R",repo,"--yes"], False)
    for m in miles:
        run(["gh","api","-X","DELETE",f"repos/{repo}/milestones/{m}"], False)
    print("RESET: done.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--start", required=True, help="Monday of Week 1, YYYY-MM-DD")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-week", type=int, default=3,
                    help="skip tasks for weeks before this one")
    ap.add_argument("--reset", action="store_true",
                    help="delete ALL existing issues and milestones in the repo first (needs admin)")
    ap.add_argument("--yes", action="store_true", help="skip the DELETE confirmation")
    ap.add_argument("--to-week", type=int, default=13,
                    help="skip tasks for weeks after this one (use with --from-week to release one week at a time)")
    ap.add_argument("--tasks", default="tasks.csv",
                    help="task file; use sprint_tasks.csv for the short sprints with their own due dates")
    ap.add_argument("--sprint", default="",
                    help="with sprint_tasks.csv: release only this sprint, e.g. S1 (or S1,S2)")
    ap.add_argument("--catchup-until", type=int, default=0,
                    help="merge all tasks from --from-week up to this week into one catch-up milestone")
    ap.add_argument("--catchup-due", default="",
                    help="due date (YYYY-MM-DD) for the catch-up milestone")
    a = ap.parse_args()
    catch = a.catchup_until >= a.from_week and a.catchup_due
    CATCH_TITLE = f"Catch-up (Weeks {a.from_week}-{a.catchup_until})"
    start = date.fromisoformat(a.start)
    friday = lambda w: start + timedelta(days=(w - 1) * 7 + 4)

    if a.reset:
        reset(a.repo, a.dry_run, a.yes)

    roles = {int(r["role"]): r for r in csv.DictReader(open("roles.csv", encoding="utf-8"))}

    for rid, r in roles.items():
        run(["gh","label","create",f"role-{rid}","--color",COLORS[rid-1],
             "--description",r["role_name"],"--force","-R",a.repo], a.dry_run)

    task_rows = list(csv.DictReader(open(a.tasks, encoding="utf-8")))
    custom = "due" in task_rows[0]
    if custom and a.sprint:
        wanted = {x.strip().upper() for x in a.sprint.split(",")}
        task_rows = [t for t in task_rows if t["sprint"].upper() in wanted]
    if custom:
        seen = set()
        for t in task_rows:
            if t["milestone"] not in seen:
                seen.add(t["milestone"])
                run(["gh","api",f"repos/{a.repo}/milestones","-f",f"title={t['milestone']}",
                     "-f",f"due_on={t['due']}T23:59:59Z"], a.dry_run)
        catch = False
    if catch:
        run(["gh","api",f"repos/{a.repo}/milestones","-f",f"title={CATCH_TITLE}",
             "-f",f"due_on={a.catchup_due}T23:59:59Z"], a.dry_run)
    for w, title in ({} if custom else MILESTONES).items():
        if w < a.from_week or w > a.to_week or (catch and w <= a.catchup_until):
            continue
        run(["gh","api",f"repos/{a.repo}/milestones","-f",f"title={title}",
             "-f",f"due_on={friday(w).isoformat()}T23:59:59Z"], a.dry_run)

    for t in task_rows:
        rid = int(t["role"])
        if custom:
            w, due, milestone = t["sprint"], t["due"], t["milestone"]
        else:
            w = int(t["week"])
            if w < a.from_week or w > a.to_week:
                continue
            in_catch = catch and w <= a.catchup_until
            due = a.catchup_due if in_catch else friday(w).isoformat()
            milestone = CATCH_TITLE if in_catch else MILESTONES[w]
        r = roles[rid]
        reviewer = roles[rid % 11 + 1]
        when = (f"**Sprint:** {w}" if custom else f"**Week:** {w}")
        steps = (
            "- Today: read this issue and reply `started` in the group chat.\n"
            "- Halfway to the deadline: comment a one-line progress update.\n"
            "- The day before it is due: open a pull request that says `Closes #<this issue>`.\n"
            f"- Due date: reviewer ({reviewer['role_name']}"
            f"{' - @' + reviewer['github_username'] if reviewer['github_username'] else ''}) approves and merges.\n\n"
        ) if custom else (
            "- Monday: read this issue and ask questions in the group chat.\n"
            "- Wednesday: comment with a short progress update.\n"
            "- Thursday: open a pull request that says `Closes #<this issue>`.\n"
            f"- Friday: reviewer ({reviewer['role_name']}"
            f"{' - @' + reviewer['github_username'] if reviewer['github_username'] else ''}) approves and merges.\n\n"
        )
        body = (
            f"**Role:** {r['role_name']}  \n"
            f"{when}, due **{due}**\n\n"
            f"**Task:** {t['title']}\n\n"
            f"{('**Start here:** ' + t['hint'] + chr(10) + chr(10)) if t.get('hint') else ''}"
            f"**Done when:** `{t['deliverable']}` is committed and merged via a pull request.\n\n"
            f"**How to finish on time**\n"
            f"{steps}"
            f"Stuck? Comment `blocked` and tag the Project Lead early."
        )
        cmd = ["gh","issue","create","-R",a.repo,
               "--title",f"[{w if custom else 'W' + str(w)}] R{rid}: {t['title']}",
               "--body",body,"--label",f"role-{rid}",
               "--milestone",milestone]
        if r["github_username"]:
            cmd += ["--assignee", r["github_username"]]
        run(cmd, a.dry_run)
        if not a.dry_run:
            time.sleep(1.2)  # stay under GitHub's rate limit

if __name__ == "__main__":
    main()
