<div align="center">

# Magistral Small 1.2

**Cloudera AI Workbench · 24B BF16 · One NVIDIA A100 or H100**

[Español](#español) · [English](#english) · [Modelo / Model](https://huggingface.co/mistralai/Magistral-Small-2509)

</div>

![Probador web con la petición JSON, la respuesta y el razonamiento en paneles separados / Playground with separate JSON request, response and reasoning panels](assets/magistral-playground.jpg)

*Captura del probador local con una respuesta simulada · Local playground screenshot with a simulated response.*

---

## Español

[Instalar](#instalar-en-cloudera) · [Actualizar](#actualizar-en-cloudera) · [CUDA](#elegir-versión-de-cuda) · [Perfiles GPU](#perfiles-gpu) · [API](#api-y-probador) · [Diagnóstico](#diagnóstico)

Sirve el checkpoint oficial `mistralai/Magistral-Small-2509` con vLLM y una API compatible con OpenAI. El probador web permite enviar texto e imágenes, ver razonamiento y llamadas a funciones, solicitar JSON y recibir respuestas en streaming SSE.

### Instalar en Cloudera


1. En **Cloudera AI Workbench**, abre el proyecto creado desde este repositorio y entra en **Applications**.
2. Pulsa **New Application**. Pon `magistral-small` en **Name** y, si está libre, en **Subdomain**.
3. En **Script**, selecciona **`app.py`** en la raíz del proyecto.
4. En **Runtime** y **Resource Profile**, usa estos valores. La cantidad de GPU se configura en el perfil de recursos de la propia Application.

   | Campo | Valor para la primera prueba |
   | --- | --- |
   | Runtime | **NVIDIA GPU Edition**. Se recomienda Python **3.11** para la primera prueba. El script también admite Python 3.13 con un Runtime GPU compatible. |
   | GPU / NVIDIA GPUs | **1** A100 o H100 completa. Si hay selector de grupo de recursos, elige el de tu GPU. |
   | CPU y memoria del host | **8 vCPU y 64 GiB de RAM** como punto de partida. |
   | Disco del proyecto | Procura tener **100 GiB libres** para pesos, paquetes y cachés. |

5. En **Set Environment Variables**, añade esta única fila si quieres dejar el perfil explícito. Puedes dejar la lista vacía y el script también seleccionará la GPU automáticamente.

   | Nombre | Valor |
   | --- | --- |
   | `MISTRAL_GPU_PROFILE` | `auto` |

   Si prefieres indicar la familia manualmente, usa `a100` para tu prueba o `h100` para el cliente. Los parsers de razonamiento y herramientas ya se configuran como `mistral`. Cloudera asigna el puerto mediante `CDSW_APP_PORT`.
6. Pulsa **Create Application**. Espera a que aparezca **Running** y abre la URL de la Application. El log debe mostrar `GPU:` y, al terminar de cargar el modelo, `Application startup complete`. [Creación de Applications en Cloudera](https://docs.cloudera.com/machine-learning/cloud/applications/)
7. En el probador, deja **Texto libre** y **Streaming SSE** activado, usa **`max_tokens=2048`** y envía «Explica en dos frases cómo funciona un termostato». Después puedes subir una imagen o probar la función con «Consulta el estado del pedido A123».

El instalador crea un virtualenv aislado para la versión de Python y vLLM, instala el wheel CUDA con sus dependencias y verifica la GPU y las extensiones nativas de la plataforma CUDA de vLLM. El primer arranque descarga también los pesos. Los siguientes reutilizan el entorno y la caché de modelos si permanecen en almacenamiento persistente.

```mermaid
flowchart LR
  A[Cloudera ejecuta app.py] --> B[Instalación aislada de vLLM]
  B --> C[Detección y selección de GPU]
  C --> D[Magistral Small 1.2]
  D --> E[API OpenAI y SSE]
  D --> F[Probador de texto e imagen]
```

### Actualizar en Cloudera

1. Abre el terminal de una sesión del mismo proyecto y entra en la carpeta del repositorio de Magistral.
2. Comprueba que `origin` apunta al repositorio de Magistral y que estás en `main`. Revisa los cambios locales si los hay.

   ```bash
   git status --short --branch
   git remote -v
   git pull --ff-only origin main
   ```

3. En **Applications → Overview → Settings**, verifica que el script es `app.py` y que hay una GPU asignada. Guarda los cambios y pulsa **Restart** para ejecutar la versión actualizada. [Editar una Application en Cloudera](https://docs.cloudera.com/machine-learning/cloud/applications/)

### Elegir versión de CUDA

Ejecuta `nvidia-smi` en el Runtime asignado a la Application y revisa el **Driver Version**. Para CUDA 13.0, NVIDIA indica un driver de la rama R580 o posterior en la configuración estándar. Puedes mantener Python 3.13 con ambas instalaciones. [Compatibilidad de drivers NVIDIA](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-toolkit-and-minimum-required-driver-version-for-cuda-minor-version-compatibility)

| Entorno | Variables de la Application |
| --- | --- |
| Driver compatible con CUDA 13.0 | `MISTRAL_GPU_PROFILE=auto`. El instalador elige vLLM 0.34.0 para CUDA 13.0. |
| Runtime limitado a CUDA 12.9 | `MISTRAL_GPU_PROFILE=auto` y `VLLM_VERSION=0.32.0`. El instalador elige el wheel oficial `+cu129`. |

Cada combinación usa su propio virtualenv. Al actualizar desde la primera versión del proyecto puedes dejar `MISTRAL_FORCE_REINSTALL` sin configurar. Si habías fijado manualmente `VLLM_WHEEL_URL` o `PYTORCH_INDEX_URL`, revisa que coincidan con CUDA y vLLM antes de reiniciar. [vLLM 0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#install) · [Wheels de vLLM 0.32.0](https://github.com/vllm-project/vllm/releases/expanded_assets/v0.32.0)

### Perfiles GPU

| GPU completa | Perfil | Contexto inicial | Secuencias activas | Ejecución |
| --- | --- | ---: | ---: | --- |
| A100 de 40 GB | `a100-40` | 8 192 | 1 | Eager y hasta 20 GiB de pesos en RAM |
| A100 de 80 GB | `a100-80` | 16 384 | 2 | Eager y pesos en GPU |
| H100 de 80 GB o más | `h100` | 32 768 | 8 | Compilación y CUDA Graphs |

La configuración inicial usa FlashAttention (`FLASH_ATTN`). vLLM elige la versión del kernel según la GPU. El perfil de 40 GB conserva el checkpoint oficial descargando pesos a RAM. Está pensado para pruebas de compatibilidad y su velocidad depende del enlace CPU–GPU. Los perfiles son valores iniciales pendientes de medir en Cloudera. El modelo admite hasta 128K, pero el máximo efectivo depende de la memoria que quede al cargar el modelo y preparar la caché KV. [Ficha oficial](https://huggingface.co/mistralai/Magistral-Small-2509) · [Argumentos de vLLM 0.34](https://docs.vllm.ai/en/v0.34.0/cli/serve/)

### Configuración

Configura las variables en la Application y reinicia para aplicar cambios.

| Variable | Descripción |
| --- | --- |
| `MISTRAL_GPU_PROFILE` | `auto` por defecto. También acepta `a100` (detecta la memoria), `a100-40`, `a100-80` o `h100`. Un perfil explícito se valida contra la GPU asignada. |
| `MISTRAL_MAX_MODEL_LEN` | Contexto total por petición, incluida la salida. |
| `MISTRAL_MAX_NUM_SEQS` / `MISTRAL_MAX_BATCHED_TOKENS` | Concurrencia y presupuesto de tokens por lote. |
| `MISTRAL_ENFORCE_EAGER` | Usa `true` para diagnosticar fallos de compilación o captura de CUDA Graphs. |
| `MISTRAL_SHOW_TORCH_DEPRECATIONS` | Usa `true` para ver los tres avisos de compatibilidad de PyTorch sobre `_opaque_base`, `register_opaque_type` y `typ='value'`. El resto de avisos y errores sigue visible con el valor por defecto (`false`). |
| `VLLM_LOGGING_COLOR` | Controla el color ANSI de los logs de la app y de vLLM. `1` lo activa también en la captura de Cloudera (por defecto), `0` lo desactiva y `auto` lo activa en terminales. Si el visor muestra caracteres de escape, usa `0`. |
| `MISTRAL_ATTENTION_BACKEND` | `FLASH_ATTN` por defecto. Para diagnosticar un problema con FlashAttention prueba `TRITON_ATTN`. |
| `MISTRAL_CPU_OFFLOAD_GB` | GiB de pesos que pueden permanecer en la RAM del host. |
| `MISTRAL_GPU_MEMORY_UTILIZATION` | Límite opcional de VRAM reservado para vLLM. Por defecto vLLM dimensiona la caché con la memoria disponible. |
| `MISTRAL_MODEL_ID` / `MISTRAL_SERVED_MODEL_NAME` | Checkpoint o snapshot en formato Mistral, y nombre público de la API. |
| `MISTRAL_API_KEY` | Clave Bearer opcional para la API de vLLM. Usa las opciones de acceso de Cloudera para proteger la Application. |
| `MISTRAL_ALLOWED_MEDIA_DOMAINS` | Lista separada por comas para limitar URLs remotas a dominios de confianza. El probador envía imágenes como data URLs. |
| `MISTRAL_DOWNLOAD_KERNELS` | `true` ejecuta `vllm download-kernels` al instalar. Requiere acceso a las descargas de FlashInfer. |
| `MISTRAL_FORCE_REINSTALL` | `true` fuerza la reinstalación. Vuelve a `false` después del arranque. |
| `VLLM_VERSION` / `VLLM_CUDA_VERSION` / `VLLM_WHEEL_URL` / `PYTORCH_INDEX_URL` | Por defecto, vLLM 0.34.0 para CUDA 13.0. Para CUDA 12.9 usa `VLLM_VERSION=0.32.0`. En configuraciones con mirrors, ajusta el wheel y el índice PyTorch según la variante. |
| `HF_HOME` / `HF_TOKEN` | Caché persistente y credencial opcional para Hugging Face. |

### API y probador

- `GET /` abre el probador con el perfil activo y la URL base.
- `GET /health` comprueba el estado del servidor y `GET /v1/models` lista el nombre servido.
- `POST /v1/chat/completions` admite texto, una imagen, instrucciones de sistema, parámetros de generación y `stream: true`. La respuesta puede incluir `reasoning`, `content` y `tool_calls`.
- El probador permite usar `response_format` para JSON o JSON Schema. El razonamiento se muestra aparte, también al usar streaming.
- Los dos parsers usan el valor `mistral`. Con herramientas, el cliente ejecuta la función si procede y envía al modelo el resultado como mensaje `tool`. La prueba de la portada se limita a mostrar la llamada recibida. [Herramientas en vLLM](https://docs.vllm.ai/en/v0.34.0/features/tool_calling/) · [Receta oficial de Magistral](https://huggingface.co/mistralai/Magistral-Small-2509#vllm-recommended)

```bash
curl -N "$APP_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "magistral-small-1.2-24b",
    "messages": [{"role": "user", "content": "Explica en dos frases cómo funciona un termostato."}],
    "max_tokens": 2048,
    "stream": true
  }'
```

Si configuraste una clave, añade la cabecera `Authorization: Bearer …`. El acceso remoto también puede depender de cómo autentique Cloudera.

### Diagnóstico

Busca la cabecera `------ INICIO TEXTO DE LA APP -------` en la ventana de logs. Cada línea del bloque empieza por `-->` y el cierre tiene el mismo ancho que la cabecera. Los mensajes de pip y vLLM aparecen fuera de estos bloques.

Si el log antiguo se corta con `Truncating text` y termina en un `CalledProcessError` dentro de `detect_gpu`, la instalación de paquetes ya dio paso al chequeo de GPU, CUDA y `vllm._C`. El código de salida por sí solo no identifica cuál falló. Actualiza el proyecto y reinicia con una GPU asignada. La barra de progreso de pip está desactivada y el log muestra el detalle debajo de `Falló la comprobación de GPU/CUDA`. Si vuelve a fallar, copia ese bloque y la salida de `nvidia-smi` ejecutado con el mismo Runtime y perfil de GPU.

| Síntoma | Qué revisar |
| --- | --- |
| GPU no visible o `Failed to infer device type` | Confirma que la Application tenga una GPU asignada y comprueba `nvidia-smi` en el mismo Runtime. |
| `No module named 'vllm._C'` con GPU detectada | El bootstrap antiguo comprobaba el nombre anterior de la extensión. Actualiza el proyecto. vLLM 0.34.0 carga `vllm._C_stable_libtorch` desde su plataforma CUDA. |
| `la plataforma CUDA de vLLM no carga` | Revisa el detalle de la biblioteca que falta y que wheel, PyTorch y driver sean compatibles con la variante de CUDA elegida. |
| Memoria GPU insuficiente | Reduce el contexto y luego las secuencias o los tokens por lote. En A100 de 40 GB confirma el perfil y la RAM disponible. |
| Fallo al compilar en H100 | Prueba `MISTRAL_ENFORCE_EAGER=true` para verificar el arranque. Comprueba el toolchain antes de volver a activar la compilación. |
| La respuesta solo contiene razonamiento o acaba en `length` | Aumenta `max_tokens` dejando espacio para el mensaje dentro del contexto. |

El instalador desactiva por defecto los caminos de DeepGEMM y el sampler FlashInfer para evitar el problema de NVCC observado en Cloudera. [Instalación CUDA de vLLM](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)

---

## English

[Install](#install-on-cloudera) · [Update](#update-on-cloudera) · [CUDA](#choose-a-cuda-version) · [GPU profiles](#gpu-profiles) · [API](#api-and-playground) · [Troubleshooting](#troubleshooting)

Serve the official `mistralai/Magistral-Small-2509` checkpoint with vLLM through an OpenAI-compatible API. The web playground accepts text and images, displays reasoning and tool calls, and supports structured JSON and SSE streaming.

### Install on Cloudera

1. Open the project created from this repository in **Cloudera AI Workbench**, then go to **Applications**.
2. Click **New Application**. Enter `magistral-small` as the **Name** and, if available, the **Subdomain**.
3. For **Script**, select **`app.py`** at the repository root.
4. Configure the **Runtime** and the Application's **Resource Profile**.

   | Field | First run |
   | --- | --- |
   | Runtime | **NVIDIA GPU Edition**. Python **3.11** is recommended for the first run. Python 3.13 is also supported with a compatible GPU Runtime. |
   | GPU / NVIDIA GPUs | **1** full A100 or H100. Select the corresponding GPU resource group if your workspace offers that option. |
   | CPU and host memory | Start with **8 vCPUs and 64 GiB of RAM**. |
   | Project disk | Allow around **100 GiB of free space** for weights, packages and caches. |

5. In **Set Environment Variables**, set **`MISTRAL_GPU_PROFILE=auto`**. Auto detection is also the default when the variable is omitted. Use `a100` or `h100` if you want to require a specific GPU family. Both reasoning and tool-call parsers are configured as `mistral`. Cloudera provides the port through `CDSW_APP_PORT`.
6. Click **Create Application**. Wait for **Running**, then open the Application URL. Look for `GPU:` and `Application startup complete` in the logs. [Cloudera Application setup](https://docs.cloudera.com/machine-learning/cloud/applications/)
7. In the playground, use **Texto libre** (free text), enable **Streaming SSE**, and set **`max_tokens=2048`**. Try “Explain how a thermostat works in two sentences.” Then attach an image or enable the tool-call demo and ask “Check the status of order A123.”

On the first run, the bootstrap creates an isolated Python environment, installs the vLLM CUDA wheel and its dependencies, checks GPU access, and downloads the model weights. Later runs reuse the environment and model cache when both are on persistent storage.

### Update on Cloudera

1. Open a terminal in a Workbench session for the same project and go to the Magistral repository directory.
2. Check that `origin` points to the Magistral repository and that the current branch is `main`. Review any local changes before pulling.

   ```bash
   git status --short --branch
   git remote -v
   git pull --ff-only origin main
   ```

3. In **Applications → Overview → Settings**, verify that the script is `app.py` and that one GPU is assigned. Save your changes and click **Restart** to run the updated script. [Editing a Cloudera Application](https://docs.cloudera.com/machine-learning/cloud/applications/)

### Choose a CUDA version

Run `nvidia-smi` in the Runtime assigned to the Application and check **Driver Version**. NVIDIA lists R580 or newer for standard CUDA 13.0 compatibility. Python 3.13 can be used with either stack below. [NVIDIA driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-toolkit-and-minimum-required-driver-version-for-cuda-minor-version-compatibility)

| Environment | Application variables |
| --- | --- |
| Driver supports CUDA 13.0 | `MISTRAL_GPU_PROFILE=auto`. The bootstrap uses vLLM 0.34.0 for CUDA 13.0. |
| Runtime limited to CUDA 12.9 | `MISTRAL_GPU_PROFILE=auto` and `VLLM_VERSION=0.32.0`. The bootstrap uses the official `+cu129` wheel. |

Each combination has its own virtual environment. Leave `MISTRAL_FORCE_REINSTALL` unset for a normal update. If you have configured `VLLM_WHEEL_URL` or `PYTORCH_INDEX_URL`, check that they match the chosen vLLM and CUDA versions. [vLLM 0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#install) · [vLLM 0.32.0 wheels](https://github.com/vllm-project/vllm/releases/expanded_assets/v0.32.0)

### GPU profiles

| Full GPU | Profile | Initial context | Active sequences | Execution |
| --- | --- | ---: | ---: | --- |
| A100 40 GB | `a100-40` | 8,192 | 1 | Eager mode, up to 20 GiB of weights offloaded to host RAM |
| A100 80 GB | `a100-80` | 16,384 | 2 | Eager mode, weights in GPU memory |
| H100 80 GB or more | `h100` | 32,768 | 8 | Compilation and CUDA Graphs |

vLLM selects a FlashAttention kernel for the GPU. The 40 GB profile keeps the official checkpoint by offloading some weights to host RAM. It is intended for compatibility testing and performance depends on CPU-to-GPU bandwidth. These profiles are starting points for testing in Cloudera. The model supports up to 128K tokens, with the usable context determined by the memory available for KV cache. [Model card](https://huggingface.co/mistralai/Magistral-Small-2509) · [vLLM arguments](https://docs.vllm.ai/en/v0.34.0/cli/serve/)

### Configuration

Set these variables in the Application and restart to apply changes.

| Variable | Purpose |
| --- | --- |
| `MISTRAL_GPU_PROFILE` | Defaults to `auto`. Also accepts `a100` (detect memory size), `a100-40`, `a100-80` or `h100`. The GPU must match an explicit profile. |
| `MISTRAL_MAX_MODEL_LEN` | Total context per request, including output tokens. |
| `MISTRAL_MAX_NUM_SEQS` / `MISTRAL_MAX_BATCHED_TOKENS` | Concurrent sequences and token budget per batch. |
| `MISTRAL_ENFORCE_EAGER` | Use `true` when diagnosing compilation or CUDA Graph capture errors. |
| `MISTRAL_SHOW_TORCH_DEPRECATIONS` | Set to `true` to show the three PyTorch compatibility warnings about `_opaque_base`, `register_opaque_type`, and `typ='value'`. Other warnings and errors remain visible with the default (`false`). |
| `VLLM_LOGGING_COLOR` | Controls ANSI colors in app and vLLM logs. `1` also enables colors in captured Cloudera logs (default), `0` disables them, and `auto` enables them in terminals. If the viewer displays raw escape sequences, use `0`. |
| `MISTRAL_ATTENTION_BACKEND` | Defaults to `FLASH_ATTN`. Try `TRITON_ATTN` when diagnosing a FlashAttention error. |
| `MISTRAL_CPU_OFFLOAD_GB` | GiB of weights that may reside in host RAM. |
| `MISTRAL_GPU_MEMORY_UTILIZATION` | Optional GPU memory limit. vLLM sizes the cache from available memory by default. |
| `MISTRAL_MODEL_ID` / `MISTRAL_SERVED_MODEL_NAME` | Checkpoint or local snapshot in Mistral format, and the model name advertised by the API. |
| `MISTRAL_API_KEY` | Optional vLLM Bearer token. Configure Application access in Cloudera separately. |
| `MISTRAL_ALLOWED_MEDIA_DOMAINS` | Comma-separated allowlist for remote media URLs. The playground uploads images as data URLs. |
| `MISTRAL_DOWNLOAD_KERNELS` | Set to `true` to run `vllm download-kernels` during installation. Requires access to FlashInfer downloads. |
| `MISTRAL_FORCE_REINSTALL` | Set to `true` to reinstall once, then return it to `false`. |
| `VLLM_VERSION` / `VLLM_CUDA_VERSION` / `VLLM_WHEEL_URL` / `PYTORCH_INDEX_URL` | Defaults to vLLM 0.34.0 for CUDA 13.0. For CUDA 12.9, use `VLLM_VERSION=0.32.0`. Select a matching wheel and PyTorch index when using mirrors. |
| `HF_HOME` / `HF_TOKEN` | Persistent Hugging Face cache and optional Hub token. |

### API and playground

| Route | Purpose |
| --- | --- |
| `GET /` | Playground, active GPU profile and base URL |
| `GET /health` | Server health |
| `GET /v1/models` | Model names available to clients |
| `GET /docs` | Interactive OpenAPI reference |
| `POST /v1/chat/completions` | Text or image input, system instructions, generation parameters and optional SSE streaming |

Set `response_format` to request JSON or JSON Schema. The playground displays `reasoning` separately from the final `content`. The tool demo displays `tool_calls`. In an integration, the client can execute the requested function and return the result in a `tool` message. [vLLM tool calling](https://docs.vllm.ai/en/v0.34.0/features/tool_calling/) · [Magistral deployment example](https://huggingface.co/mistralai/Magistral-Small-2509#vllm-recommended)

```bash
curl -N "$APP_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "magistral-small-1.2-24b",
    "messages": [{"role": "user", "content": "Explain how a thermostat works in two sentences."}],
    "max_tokens": 2048,
    "stream": true
  }'
```

Set `APP_URL` to the Application URL. If you set an API key, add the `Authorization: Bearer …` header. External access may also require Cloudera authentication.

### Troubleshooting

In the Application logs, look for `------ INICIO TEXTO DE LA APP -------`. The bootstrap prefixes each line with `-->`. Logs from pip and vLLM appear outside those blocks.

| Symptom | What to check |
| --- | --- |
| GPU unavailable or `Failed to infer device type` | Assign one GPU to the Application and run `nvidia-smi` with the same Runtime and resource profile. |
| `No module named 'vllm._C'` with a visible GPU | Update the project. The old bootstrap checked an obsolete extension name. vLLM 0.34.0 loads `vllm._C_stable_libtorch` through its CUDA platform. |
| `la plataforma CUDA de vLLM no carga` | Read the missing library error and check that the wheel, PyTorch and NVIDIA driver support the selected CUDA version. |
| Out of GPU memory | Reduce the context first, then the active sequences or tokens per batch. For the 40 GB A100, check the selected profile and available host RAM. |
| Compilation failure on H100 | Try `MISTRAL_ENFORCE_EAGER=true` to check startup. Inspect the toolchain before re-enabling compilation. |
| Only reasoning appears or generation ends with `length` | Increase `max_tokens` while leaving room for the prompt within the context. |

If an older log is truncated and ends with `CalledProcessError` in `detect_gpu`, update the project and restart. The current bootstrap reports the detailed cause under `Falló la comprobación de GPU/CUDA`. Save that block and the output of `nvidia-smi` if you need to report the problem. The bootstrap disables DeepGEMM and the FlashInfer sampler by default to avoid NVCC failures seen in Cloudera. [vLLM CUDA installation](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)
