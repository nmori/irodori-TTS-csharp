@echo off
chcp 65001 >nul
rem Irodori-TTS（VOICEVOX 用）のキャラクター作成ページを開く。
rem VOICEVOX が起動していれば、VOICEVOX が動かしているエンジン（ポート 50121）をそのまま使う。
rem 止まっていれば、このフォルダの exe を VOICEVOX と同じ設定（声フォルダも同じ）で起動する。
setlocal
set "PORT=50121"
set "URL=http://127.0.0.1:%PORT%"
cd /d "%~dp0"

curl -s -o nul "%URL%/version"
if not errorlevel 1 goto open

echo Irodori-TTS エンジンを起動しています(初回はモデルのダウンロードで数分かかります)...
start "Irodori-TTS エンジン (このウィンドウを閉じると停止します)" irodori-tts-server.exe --voicevox --host 127.0.0.1 --port %PORT%

:wait
timeout /t 1 /nobreak >nul
curl -s -o nul "%URL%/version"
if errorlevel 1 goto wait

:open
start "" "%URL%/"
endlocal
