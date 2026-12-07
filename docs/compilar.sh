#!/usr/bin/env bash
# Compila los cuatro documentos a PDF. Uso: bash docs/compilar.sh [documento.tex ...]
#
# Usa `tectonic` si está instalado; si no, la imagen de Docker que lo trae.
# La primera vez descarga los paquetes de LaTeX (unos 3 minutos); después es rápido.
set -euo pipefail
cd "$(dirname "$0")"

documentos=("$@")
if [ ${#documentos[@]} -eq 0 ]; then
  documentos=(informe_tecnico.tex manual_tecnico.tex manual_usuario.tex bitacora.tex)
fi

for doc in "${documentos[@]}"; do
  echo "== $doc"
  if command -v tectonic >/dev/null; then
    tectonic "$doc"
  else
    # Se monta la carpeta del proyecto para que el documento vea ../figuras.
    docker run --rm -v "$(cd .. && pwd)":/proyecto -w /proyecto/docs \
      -u "$(id -u):$(id -g)" -e HOME=/proyecto/docs/.tectonic \
      dxjoke/tectonic-docker:latest tectonic "$doc"
  fi
done
