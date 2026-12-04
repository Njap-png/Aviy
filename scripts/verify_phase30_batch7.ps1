$ErrorActionPreference = 'Stop'

$repo = 'C:\Users\ADMIN\Documents\Aviy'
$worktree = 'C:\Users\ADMIN\Documents\Aviy-Phase30-B7-Verification'
$branch = 'phase30-b7-evidence-backed-roadmap'
$venv = Join-Path $repo '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$ruff = Join-Path $venv 'Scripts\ruff.exe'
$pyright = Join-Path $venv 'Scripts\pyright.exe'

if (-not (Test-Path (Join-Path $worktree '.git'))) { throw "Batch 7 worktree is missing: $worktree" }
if (-not (Test-Path $python)) { throw "Python not found: $python" }
if (-not (Test-Path $ruff)) { throw "Ruff not found: $ruff" }
if (-not (Test-Path $pyright)) { throw "Pyright not found: $pyright" }

Set-Location $worktree

Write-Host "`n=== PRECONDITIONS ===" -ForegroundColor Cyan
$currentBranch = (git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not read current branch.' }
if ($currentBranch -ne $branch) { throw "Expected branch '$branch'; found '$currentBranch'." }
$before = @(git status --porcelain)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect worktree status.' }
if ($before.Count -gt 0) {
    $before | ForEach-Object { Write-Host $_ }
    throw 'Worktree must be clean before verification. Inspect changes; do not discard them.'
}

Write-Host "`n=== FETCH AND FAST-FORWARD ===" -ForegroundColor Cyan
git fetch origin $branch
if ($LASTEXITCODE -ne 0) { throw 'Could not fetch Batch 7 branch.' }
git fetch origin main
if ($LASTEXITCODE -ne 0) { throw 'Could not fetch origin/main.' }
git merge --ff-only "origin/$branch"
if ($LASTEXITCODE -ne 0) { throw 'Batch 7 branch cannot be fast-forwarded safely.' }

$head = (git rev-parse HEAD).Trim()
$remoteHead = (git rev-parse "origin/$branch").Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not verify branch HEAD.' }
if ($head -ne $remoteHead) { throw "Local HEAD $head does not match origin/$branch $remoteHead." }
Write-Host "Verified HEAD: $head" -ForegroundColor Green

$env:VIRTUAL_ENV = $venv
$env:PATH = (Join-Path $venv 'Scripts') + ';' + $env:PATH
$env:PYTHONPATH = $worktree

Write-Host "`n=== PYTHON ===" -ForegroundColor Cyan
& $python --version
if ($LASTEXITCODE -ne 0) { throw 'Python check failed.' }

Write-Host "`n=== FOCUSED PHASE 30 TESTS ===" -ForegroundColor Cyan
& $python -m pytest -q tests/test_phase30_research_roadmap.py tests/test_phase30_statistical_analysis.py tests/test_phase30_capability_contract.py tests/test_phase30_trusted_evidence.py tests/test_phase30_operator_preflight.py
if ($LASTEXITCODE -ne 0) { throw 'Focused Phase 30 tests failed.' }

Write-Host "`n=== FULL RUFF ===" -ForegroundColor Cyan
& $ruff check aviy tests
if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }

Write-Host "`n=== FULL PYRIGHT ===" -ForegroundColor Cyan
& $pyright aviy tests
if ($LASTEXITCODE -ne 0) { throw 'Pyright failed.' }

Write-Host "`n=== FULL PYTEST ===" -ForegroundColor Cyan
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Full pytest suite failed.' }

Write-Host "`n=== DIFF CHECK ===" -ForegroundColor Cyan
git diff --check origin/main...HEAD
if ($LASTEXITCODE -ne 0) { throw 'Git diff check failed.' }

Write-Host "`n=== FINAL WORKTREE STATUS ===" -ForegroundColor Cyan
$status = @(git status --porcelain)
if ($LASTEXITCODE -ne 0) { throw 'Could not read final worktree status.' }
$unexpected = @($status | Where-Object { $_ -notmatch '^\?\? aviy\.egg-info[\\/]' -and $_ -notmatch '^.{2} aviy\.egg-info[\\/]' })
$status | ForEach-Object { Write-Host $_ }
if ($unexpected.Count -gt 0) { throw 'Unexpected worktree changes detected. Generated aviy.egg-info changes are preserved and not staged.' }

Write-Host "`n=== BATCH 7 VERIFICATION PASSED ===" -ForegroundColor Green
Write-Host "Branch: $branch"
Write-Host "HEAD: $head"
Write-Host 'No commit, push, cleanup, or staging was performed.'
Write-Host 'PowerShell remains open.'
