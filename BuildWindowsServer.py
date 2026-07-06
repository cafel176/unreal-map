import subprocess, sys, shutil, time, os, glob

EnginePath = r"D:/UE_427/Engine"
assert os.path.exists(EnginePath), f"Cannot find Unreal Engine at this path {EnginePath}"
Windows_Only = False
Build = 'Test' # Development/Test/shipping
Platform = 'Win64'  # Win64/Linux

# 强制禁用 Incredibuild/XGE（未激活许可证时 standalone 模式会白白消耗内存导致 OOM）
os.environ['UseXGE'] = 'False'
os.environ['XGE_NOT_AVAILABLE'] = '1'
def print亮绿(*kw,**kargs):
    print("\033[1;32m",*kw,"\033[0m",**kargs)

time_mark = time.strftime("%Y-%m-%d-%H-%M", time.localtime())
try:
    shutil.rmtree('Build/WindowsServer')
except:
    pass

print亮绿(f'********* Begin Build: {Build} On {Platform} ***********')
# build server
# 以脚本所在目录为项目根目录（而非当前工作目录）
path = os.path.dirname(os.path.abspath(__file__)).replace(r'\\', '/')

process = subprocess.Popen([
    f"{EnginePath}/Build/BatchFiles/RunUAT.bat",
    f"-ScriptsForProject={path}/UHMP.uproject",  
    "BuildCookRun",
    "-nocompileeditor",
    "-nop4",
    f"-project={path}/UHMP.uproject",
    "-cook",
    "-stage",
    "-archive",
    f"-archivedirectory={path}/Build",
    "-package ",
    f"-ue4exe={EnginePath}/Binaries/Win64/UE4Editor-Cmd.exe",
    "-compressed",
    "-ddc=DerivedDataBackendGraph",
    "-pak",
    "-prereqs",
    "-nodebuginfo",
    f"-targetplatform={Platform}",
    "-build",
    "-target=UHMPServer",
    "-serverconfig=%s"%Build,
    "-utf8output",
    "-compile",
    "-NoXGE"
])
return_code = process.wait()
print亮绿('********* ********************** ***********')
print亮绿('********* ********************** ***********')
print亮绿('********* ********************** ***********')
print亮绿('********* ********************** ***********')
if (return_code!=0):
    print('fail')
    sys.exit()

