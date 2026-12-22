@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem   vAAU GitHub 一键备份脚本（Windows）
rem   链路：本地 git 仓库 + HTTPS 代理 + Windows 凭据管理器
rem
rem   用法：
rem     backup.bat                 一键备份并推送 main
rem     backup.bat test            只测链路（不改文件、不提交、不推送）
rem     backup.bat <mode> nopause  结束时不等待按键（脚本/计划任务用）
rem
rem   说明：
rem     - 仓库：https://github.com/xiaolong004/vAAU.git
rem     - 代理：http://proxyhk.zte.com.cn:80
rem     - 凭据：Windows 凭据管理器中的 git:https://github.com
rem ============================================================

set "MODE=%~1"
set "WAIT=1"
if /i "%~1"=="nopause" set "MODE=backup"
if /i "%~2"=="nopause" set "WAIT=0"
if /i "%~1"=="nopause" set "WAIT=0"
if "%MODE%"=="" set "MODE=backup"

set "REPO=%~dp0"
set "GIT_CONFIG_GLOBAL=%USERPROFILE%\.gitconfig"
set "PROXY=http://proxyhk.zte.com.cn:80"
set "BRANCH=main"

cd /d "%REPO%"
if errorlevel 1 (
    echo [失败] 无法进入仓库目录：%REPO%
    goto :fail
)

git rev-parse --is-inside-work-tree >nul 2>nul
if errorlevel 1 (
    echo [失败] 当前目录不是 git 仓库：%REPO%
    goto :fail
)

if /i "%MODE%"=="test" goto :test
if /i "%MODE%"=="backup" goto :backup
echo [失败] 未知模式：%MODE%  （可用：backup / test）
goto :fail

:test
echo.
echo === 1/3 测试 fetch 链路（ls-remote）===
git -c http.https://github.com.proxy=%PROXY% ls-remote --heads origin
if errorlevel 1 (
    echo [失败] 无法访问 GitHub，请检查代理/网络。
    goto :fail
)
echo.
echo === 2/3 测试 push 链路（dry-run，不写入远端）===
git -c http.https://github.com.proxy=%PROXY% push --dry-run origin %BRANCH%
if errorlevel 1 (
    echo [失败] push 链路不通，请检查 Windows 凭据管理器中的 git:https://github.com。
    goto :fail
)
echo.
echo === 3/3 当前工作区状态 ===
git status --short --branch
echo.
echo [通过] GitHub 备份链路正常。
goto :ok

:backup
echo.
echo === 1/3 暂存全部改动 ===
git add -A
if errorlevel 1 (
    echo [失败] git add -A 失败。
    goto :fail
)
git diff --cached --quiet
if errorlevel 1 (
    echo       提交改动...
    git commit -m "backup: %DATE% %TIME%"
    if errorlevel 1 (
        echo [失败] git commit 失败。
        goto :fail
    )
) else (
    echo       没有新改动，跳过 commit。
)
echo.
echo === 2/3 推送到 origin/%BRANCH% ===
git -c http.https://github.com.proxy=%PROXY% push origin %BRANCH%
if errorlevel 1 (
    echo [失败] 推送失败。若远端有新提交，请先执行：git pull --rebase origin %BRANCH%
    goto :fail
)
echo.
echo === 3/3 校验远端与本地一致 ===
for /f "tokens=1" %%h in ('git rev-parse HEAD') do set "LOCAL=%%h"
rem 说明：此处依赖上方 GIT_CONFIG_GLOBAL 中的 https://github.com 代理配置；for /f 内 -c 参数会被 cmd 拆词
for /f "tokens=1" %%h in ('git ls-remote origin refs/heads/%BRANCH%') do set "REMOTE=%%h"
echo       本地 HEAD : %LOCAL%
echo       远端 HEAD : %REMOTE%
if /i "%LOCAL%"=="%REMOTE%" (
    echo [通过] 备份完成，远端与本地一致。
) else (
    echo [失败] 远端 HEAD 与本地不一致，请人工检查。
    goto :fail
)
goto :ok

:ok
echo.
if "%WAIT%"=="1" pause
exit /b 0

:fail
echo.
if "%WAIT%"=="1" pause
exit /b 1
