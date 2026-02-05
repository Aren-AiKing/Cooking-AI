# GitHub Push Script
# Run this script after creating your repository on GitHub

Write-Host "==================================" -ForegroundColor Cyan
Write-Host "  GitHub Push Helper Script" -ForegroundColor Cyan
Write-Host "==================================" -ForegroundColor Cyan
Write-Host ""

# Get GitHub repository URL
$repoURL = Read-Host "Enter your GitHub repository URL (e.g., https://github.com/username/repo.git)"

if ([string]::IsNullOrWhiteSpace($repoURL)) {
    Write-Host "Error: Repository URL cannot be empty!" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Adding remote origin..." -ForegroundColor Yellow
git remote add origin $repoURL

Write-Host "Pushing to GitHub..." -ForegroundColor Yellow
git branch -M main
git push -u origin main

Write-Host ""
Write-Host "==================================" -ForegroundColor Green
Write-Host "  Done! Check your GitHub repo!" -ForegroundColor Green
Write-Host "==================================" -ForegroundColor Green
