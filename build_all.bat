@echo off
chcp 65001 >nul
echo ========================================
echo   Step 1: Build AutomationTool (VS2022)
echo ========================================

REM 使用 VS2022 的 MSBuild + Roslyn 编译器 重新构建 AutomationTool（跳过 HoloLens 等不需要的平台）
REM 只编译核心项目：AutomationTool 会自动拉取 DotNETUtilities/UnrealBuildTool/AutomationUtils 等依赖
"C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe" "D:\UE_427\Engine\Source\Programs\AutomationTool\AutomationTool.csproj" /t:Rebuild /p:Configuration=Development /p:Platform=AnyCPU /p:AutomationToolProjectOnly=true /verbosity:minimal

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] AutomationTool build FAILED!
    pause
    exit /b 1
)

echo.
echo ========================================
echo   Step 2: Build UHMP Render Client
echo ========================================
python D:\UEWork\uhmp_test\BuildWindowsRender.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] UHMP Render build FAILED!
    pause
    exit /b 1
)

echo.
echo ========================================
echo   Step 3: Build UHMP Server
echo ========================================
python D:\UEWork\uhmp_test\BuildWindowsServer.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] UHMP Server build FAILED!
    pause
    exit /b 1
)

echo.
echo ========================================
echo   ALL BUILDS SUCCESS!
echo ========================================
pause
