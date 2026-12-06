@echo off
rem Segunda Leitura 1.0: inicia a ferramenta neste computador, sem internet (etapa 7.11, D7.37).
rem Duplo clique neste arquivo, ou: iniciar.bat [--cpu] [--porta 8080]
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [Segunda Leitura] Ambiente Python nao encontrado em .venv.
  echo Instale uma vez, com internet, como explica o README: uv sync
  pause
  exit /b 1
)
if not exist "web\dist\index.html" (
  echo [Segunda Leitura] Interface compilada nao encontrada em web\dist.
  echo Ela vem pronta no repositorio; se foi apagada: cd web, npm ci, npm run build
  pause
  exit /b 1
)
echo [Segunda Leitura] Iniciando. O navegador abre sozinho; para encerrar, feche esta janela.
".venv\Scripts\python.exe" -m tcc_diag.web %*
if errorlevel 1 pause
