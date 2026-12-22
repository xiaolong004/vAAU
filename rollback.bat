@echo off
rem 仅交互控制台才切 UTF-8 代码页；输入被重定向时 chcp 会破坏 set /p
timeout /t 1 /nobreak >nul 2>&1
if not errorlevel 1 chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem   vAAU 版本回退工具（Windows）
rem
rem   用法：
rem     rollback.bat                进入交互菜单
rem     rollback.bat 编号           直接执行对应选项（如 rollback.bat 3）
rem     rollback.bat 编号 nopause   执行后不等待按键
rem
rem   说明：
rem     - 仓库：https://github.com/xiaolong004/vAAU.git
rem     - 代理：http://proxyhk.zte.com.cn:80
rem     - 回退三原则：
rem         reset  = 移动本地分支指针；未推送最干净，已推送需 force 重写远端
rem         revert = 新增一个反向提交；保留历史、可安全推送（推荐）
rem         restore= 只恢复文件内容，不动提交历史
rem   建议：已推送到 GitHub 的提交用 3 / 5（revert），不要用 2 / 4 / 6。
rem ============================================================

set "DIRECT=%~1"
set "WAIT=1"
if /i "%~2"=="nopause" set "WAIT=0"

set "REPO=%~dp0"
set "GIT_CONFIG_GLOBAL=%USERPROFILE%\.gitconfig"
set "GIT_PAGER=cat"
set "PROXY=http://proxyhk.zte.com.cn:80"

cd /d "%REPO%"
if errorlevel 1 (
    echo [失败] 无法进入仓库目录：%REPO%
    set "WAIT=1"
    goto :fatal
)

git rev-parse --is-inside-work-tree >nul 2>nul
if errorlevel 1 (
    echo [失败] 当前目录不是 git 仓库：%REPO%
    set "WAIT=1"
    goto :fatal
)

call :refresh

if not "%DIRECT%"=="" (
    set "SEL=%DIRECT%"
    goto :dispatch
)

:menu
echo.
echo ============================================================
echo   vAAU 版本回退工具
echo ============================================================
call :show_state
echo.
echo   [1] 丢弃未提交修改（恢复到当前提交，不删未跟踪文件）
echo   [2] 本地回退到上一个提交（reset --hard HEAD~1，不推送）
echo   [3] 安全撤销上一个提交并推送（revert HEAD，保留历史，推荐）
echo   [4] 本地回退到指定提交（reset --hard 提交号，不推送）
echo   [5] 安全回退到指定提交并推送（revert 提交号..HEAD，保留历史）
echo   [6] 强制回退到指定提交并推送（reset + --force-with-lease，慎用）
echo   [7] 只回退单个文件到指定提交（其他文件不动）
echo   [8] 查看状态 / 提交历史 / 远端情况
echo   [0] 退出
echo ============================================================
set "SEL="
set /p "SEL=请输入编号 [0-8]: "
if "%SEL%"=="" goto :menu
goto :dispatch

:dispatch
if "%SEL%"=="1" goto :opt1
if "%SEL%"=="2" goto :opt2
if "%SEL%"=="3" goto :opt3
if "%SEL%"=="4" goto :opt4
if "%SEL%"=="5" goto :opt5
if "%SEL%"=="6" goto :opt6
if "%SEL%"=="7" goto :opt7
if "%SEL%"=="8" goto :opt8
if "%SEL%"=="0" goto :done
echo.
echo [提示] 无效编号：%SEL%
goto :hold_fail

rem ------------------------------------------------------------
rem 选项 1：丢弃未提交修改
rem ------------------------------------------------------------
:opt1
echo.
echo [选项 1] 丢弃未提交修改，恢复到当前提交 %HEAD_SHORT%
echo   说明：已跟踪文件的未提交改动会被丢弃；未跟踪的新文件不会被删除。
git status --short
set "OK="
set /p "OK=确认丢弃? 输入 y 回车: "
if /i not "%OK%"=="y" goto :cancelled
git restore --staged .
git restore .
if errorlevel 1 goto :fail_restore
echo [完成] 工作区已恢复到 %HEAD_SHORT%。
git status --short --branch
goto :hold

rem ------------------------------------------------------------
rem 选项 2：本地回退到上一个提交
rem ------------------------------------------------------------
:opt2
call :check_dirty
if "%DIRTY%"=="1" goto :dirty_abort
git rev-parse --verify HEAD~1 >nul 2>nul
if errorlevel 1 (
    echo [失败] 没有上一个提交可回退。
    goto :hold_fail
)
echo.
echo [选项 2] 本地回退到上一个提交（reset --hard HEAD~1，不推送）
echo   当前提交：%HEAD_SHORT%
git log -1 --oneline HEAD
echo   回退后变为：
git log -1 --oneline HEAD~1
if "%PUSHED%"=="1" echo   注意：当前提交已在远端，本地回退后远端会分叉；已推送请优先用选项 3。
set "OK="
set /p "OK=确认本地回退? 输入 y 回车: "
if /i not "%OK%"=="y" goto :cancelled
git reset --hard HEAD~1
if errorlevel 1 goto :fail_reset
echo [完成] 本地已回退到上一个提交（尚未推送）。
goto :hold

rem ------------------------------------------------------------
rem 选项 3：安全撤销上一个提交并推送
rem ------------------------------------------------------------
:opt3
call :check_dirty
if "%DIRTY%"=="1" goto :dirty_abort
echo.
echo [选项 3] 安全撤销上一个提交（git revert HEAD，保留历史）并推送
git log -1 --oneline HEAD
set "OK="
set /p "OK=确认生成反向提交并推送? 输入 y 回车: "
if /i not "%OK%"=="y" goto :cancelled
git revert --no-edit HEAD
if errorlevel 1 goto :fail_revert
call :push
if errorlevel 1 goto :hold_fail
echo [完成] 已撤销上一个提交并推送到 origin/%BRANCH%。
goto :hold

rem ------------------------------------------------------------
rem 选项 4：本地回退到指定提交
rem ------------------------------------------------------------
:opt4
call :check_dirty
if "%DIRTY%"=="1" goto :dirty_abort
echo.
echo [选项 4] 本地回退到指定提交（reset --hard，不推送）
call :ask_target
if errorlevel 1 goto :hold_fail
echo   将回退到：
git log -1 --oneline "%TARGET%"
set "OK="
set /p "OK=确认本地回退? 输入 y 回车: "
if /i not "%OK%"=="y" goto :cancelled
git reset --hard "%TARGET%"
if errorlevel 1 goto :fail_reset
echo [完成] 本地已回退到 %TARGET%（尚未推送）。
echo   若目标提交已推送过，同步远端请用选项 6，或改用选项 5。
goto :hold

rem ------------------------------------------------------------
rem 选项 5：安全回退到指定提交并推送
rem ------------------------------------------------------------
:opt5
call :check_dirty
if "%DIRTY%"=="1" goto :dirty_abort
echo.
echo [选项 5] 安全回退到指定提交并推送（revert，保留历史）
call :ask_target
if errorlevel 1 goto :hold_fail
for /f "tokens=1" %%h in ('git rev-parse "%TARGET%"') do set "TARGET_FULL=%%h"
if /i "%TARGET_FULL%"=="%HEAD_FULL%" (
    echo [提示] 目标就是当前提交，无需回退。
    goto :hold
)
git merge-base --is-ancestor "%TARGET%" HEAD
if errorlevel 1 (
    echo [失败] 目标提交不是当前分支的祖先，不能用 revert 范围回退；请改用选项 6。
    goto :hold_fail
)
echo   将撤销 %TARGET% 之后的这些提交：
git log --oneline "%TARGET%..HEAD"
echo.
set "OK="
set /p "OK=确认生成反向提交并推送? 输入 y 回车: "
if /i not "%OK%"=="y" goto :cancelled
git revert --no-edit "%TARGET%..HEAD"
if errorlevel 1 goto :fail_revert
call :push
if errorlevel 1 goto :hold_fail
echo [完成] 已回退到 %TARGET% 的内容并推送到 origin/%BRANCH%。
goto :hold

rem ------------------------------------------------------------
rem 选项 6：强制回退到指定提交并推送
rem ------------------------------------------------------------
:opt6
echo.
echo [选项 6] 强制回退到指定提交并推送（reset --hard + push --force-with-lease）
echo   ★ 危险：会重写远端分支历史，已推送的提交将从分支上消失！
call :ask_target
if errorlevel 1 goto :hold_fail
echo   将回退到：
git log -1 --oneline "%TARGET%"
echo.
echo   确认方式：输入 YES（全大写）后回车
set "OK="
set /p "OK=确认强制回退并推送? 输入 YES: "
if not "%OK%"=="YES" goto :cancelled
git reset --hard "%TARGET%"
if errorlevel 1 goto :fail_reset
git -c http.https://github.com.proxy=%PROXY% push --force-with-lease origin %BRANCH%
if errorlevel 1 (
    echo [失败] 强制推送失败（可能远端有新提交，--force-with-lease 保护生效）；请先看选项 8。
    goto :hold_fail
)
echo [完成] 已强制回退并推送到 origin/%BRANCH%。
goto :hold

rem ------------------------------------------------------------
rem 选项 7：只回退单个文件到指定提交
rem ------------------------------------------------------------
:opt7
echo.
echo [选项 7] 只回退单个文件到指定提交（其他文件不动）
call :ask_target
if errorlevel 1 goto :hold_fail
set "FILE="
set /p "FILE=请输入文件路径（相对仓库根，如 GUI/vaau_gui.py；回车取消）: "
if "%FILE%"=="" goto :cancelled
git cat-file -e "%TARGET%:%FILE%" >nul 2>nul
if errorlevel 1 (
    echo [失败] 文件 "%FILE%" 在提交 %TARGET% 中不存在，或路径有误；请用 / 分隔路径。
    goto :hold_fail
)
git restore --source="%TARGET%" -- "%FILE%"
if errorlevel 1 goto :fail_restore
echo [完成] 已把 "%FILE%" 回退到 %TARGET% 的版本（尚未提交）。
echo   确认无误后运行 backup.bat 提交并推送。
git status --short
goto :hold

rem ------------------------------------------------------------
rem 选项 8：查看状态 / 历史 / 远端
rem ------------------------------------------------------------
:opt8
echo.
echo === 当前状态 ===
git status --short --branch
echo.
echo === 最近 10 条提交 ===
git log --oneline --decorate -10
echo.
echo === 未推送到 origin/%BRANCH% 的提交 ===
git log --oneline origin/%BRANCH%..HEAD
echo.
echo === 远端分支最新提交 ===
git -c http.https://github.com.proxy=%PROXY% ls-remote --heads origin %BRANCH%
goto :hold

rem ------------------------------------------------------------
rem 结束 / 通用流程
rem ------------------------------------------------------------
:done
echo.
echo 已退出，未做任何修改。
exit /b 0

:hold
echo.
if not "%DIRECT%"=="" exit /b 0
if "%WAIT%"=="1" pause
goto :menu

:hold_fail
echo.
if not "%DIRECT%"=="" exit /b 1
if "%WAIT%"=="1" pause
goto :menu

:cancelled
echo.
echo 已取消，未做任何修改。
goto :hold

:dirty_abort
echo.
echo [中止] 工作区有未提交改动（已跟踪文件）。请先执行选项 1 丢弃改动，或先提交。
goto :hold

:fail_reset
echo [失败] git reset 失败，请检查上面的报错。
goto :hold_fail

:fail_revert
echo [失败] git revert 失败（可能有冲突），请人工处理后再试。
goto :hold_fail

:fail_restore
echo [失败] 文件恢复失败，请检查上面的报错。
goto :hold_fail

:fatal
echo.
if "%WAIT%"=="1" pause
exit /b 1

rem ------------------------------------------------------------
rem 子函数
rem ------------------------------------------------------------
:refresh
for /f "tokens=*" %%b in ('git rev-parse --abbrev-ref HEAD') do set "BRANCH=%%b"
for /f "tokens=1" %%h in ('git rev-parse HEAD') do set "HEAD_FULL=%%h"
for /f "tokens=1" %%h in ('git rev-parse --short HEAD') do set "HEAD_SHORT=%%h"
set "PUSHED=0"
git merge-base --is-ancestor HEAD origin/%BRANCH% >nul 2>nul
if not errorlevel 1 set "PUSHED=1"
exit /b 0

:show_state
call :refresh
echo   分支：%BRANCH%    当前提交：%HEAD_SHORT%
git status --short --branch
if "%PUSHED%"=="1" (
    echo   当前提交已在 origin/%BRANCH% 上
) else (
    echo   当前提交尚未推送到 origin/%BRANCH%
)
exit /b 0

:check_dirty
rem 注意：for /f 的命令串里不能出现 "="（cmd 会拆词），故用 git diff 两个通道判断已跟踪文件改动
set "DIRTY=0"
for /f "delims=" %%i in ('git diff --name-only') do set "DIRTY=1"
for /f "delims=" %%i in ('git diff --cached --name-only') do set "DIRTY=1"
exit /b 0

:valid_commit
if "%TARGET%"=="" exit /b 1
git rev-parse --verify "%TARGET%" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:ask_target
echo.
echo 最近 10 条提交：
git log --oneline -10
echo.
set "TARGET="
set /p "TARGET=请输入目标提交号（如 a5537d9），直接回车取消: "
call :valid_commit
if errorlevel 1 (
    echo [失败] 无效的提交号：%TARGET%
    exit /b 1
)
exit /b 0

:push
git -c http.https://github.com.proxy=%PROXY% push origin %BRANCH%
if errorlevel 1 (
    echo [失败] 推送失败；可稍后运行 backup.bat 重试。
    exit /b 1
)
echo [通过] 已推送到 origin/%BRANCH%。
exit /b 0
