#!/bin/bash
# Prepara una máquina de Colab para consultar el oráculo real.
# Son los mismos pasos de la primera celda del notebook del curso, juntos en
# un solo lugar para que los dos notebooks de la entrega los compartan.
# Los archivos del curso (oraculo.py, ayudas.py, datos_visibles.json) no se
# bajan: ya vienen en la raíz de la entrega. Los pesos del modelo los descarga
# cargar_modelo() desde Hugging Face la primera vez.
# Después de correrlo no hace falta reiniciar el entorno de ejecución.
set -e

pip install -q -U "bitsandbytes>=0.46.1" transformers accelerate nltk spacy emoji langdetect immutabledict
python -m spacy download en_core_web_sm -q

# Los verificadores de restricciones vienen de open-instruct. oraculo.py los
# busca en esta ruta fija.
[ -d /content/open-instruct ] || git clone -q https://github.com/allenai/open-instruct /content/open-instruct

# Los datos de nltk se bajan a mano: su descargador falla detrás del proxy de Colab.
python - <<'PY'
import io, urllib.request, zipfile
BASE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages"
PAQUETES = [("tokenizers", "punkt"), ("tokenizers", "punkt_tab"),
            ("taggers", "averaged_perceptron_tagger"), ("taggers", "averaged_perceptron_tagger_eng")]
for carpeta, nombre in PAQUETES:
    with urllib.request.urlopen(f"{BASE}/{carpeta}/{nombre}.zip") as respuesta:
        zipfile.ZipFile(io.BytesIO(respuesta.read())).extractall(f"/root/nltk_data/{carpeta}")
PY
echo "entorno listo"
