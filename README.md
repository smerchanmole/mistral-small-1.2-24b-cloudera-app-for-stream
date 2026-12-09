# Magistral Small 1.2 · Cloudera AI Workbench

**Una GPU · vLLM 0.34.0 / CUDA 13.0 · API compatible con OpenAI**

Sirve el checkpoint oficial `mistralai/Magistral-Small-2509` (24B, BF16) con entrada de texto e imagen, razonamiento, llamadas a funciones y streaming SSE. La portada incluye un probador y muestra el JSON de cada petición junto con su respuesta.

## Instalar en Cloudera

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

Para una Application que ya existe, actualiza el proyecto y entra en **Applications → Overview → Settings**. Revisa **Runtime**, la GPU asignada y las variables, guarda los cambios y reinicia. [Editar una Application en Cloudera](https://docs.cloudera.com/machine-learning/cloud/applications/)

El instalador crea un virtualenv aislado para la versión de Python y vLLM, instala el wheel CUDA con sus dependencias y verifica la GPU y las extensiones nativas de la plataforma CUDA de vLLM. El primer arranque descarga también los pesos. Los siguientes reutilizan el entorno y la caché de modelos si permanecen en almacenamiento persistente.

```mermaid
flowchart LR
  A[Cloudera ejecuta app.py] --> B[Instalación aislada de vLLM]
  B --> C[Detección y selección de GPU]
  C --> D[Magistral Small 1.2]
  D --> E[API OpenAI y SSE]
  D --> F[Probador de texto e imagen]
```

## Elegir versión de CUDA

Ejecuta `nvidia-smi` en el Runtime asignado a la Application y revisa el **Driver Version**. Para CUDA 13.0, NVIDIA indica un driver de la rama R580 o posterior en la configuración estándar. Puedes mantener Python 3.13 con ambas instalaciones. [Compatibilidad de drivers NVIDIA](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-toolkit-and-minimum-required-driver-version-for-cuda-minor-version-compatibility)

| Entorno | Variables de la Application |
| --- | --- |
| Driver compatible con CUDA 13.0 | `MISTRAL_GPU_PROFILE=auto`. El instalador elige vLLM 0.34.0 para CUDA 13.0. |
| Runtime limitado a CUDA 12.9 | `MISTRAL_GPU_PROFILE=auto` y `VLLM_VERSION=0.32.0`. El instalador elige el wheel oficial `+cu129`. |

Cada combinación usa su propio virtualenv. Al actualizar desde la primera versión del proyecto puedes dejar `MISTRAL_FORCE_REINSTALL` sin configurar. Si habías fijado manualmente `VLLM_WHEEL_URL` o `PYTORCH_INDEX_URL`, revisa que coincidan con CUDA y vLLM antes de reiniciar. [vLLM 0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#install) · [Wheels de vLLM 0.32.0](https://github.com/vllm-project/vllm/releases/expanded_assets/v0.32.0)

## Perfiles GPU

| GPU completa | Perfil | Contexto inicial | Secuencias activas | Ejecución |
| --- | --- | ---: | ---: | --- |
| A100 de 40 GB | `a100-40` | 8 192 | 1 | Eager y hasta 20 GiB de pesos en RAM |
| A100 de 80 GB | `a100-80` | 16 384 | 2 | Eager y pesos en GPU |
| H100 de 80 GB o más | `h100` | 32 768 | 8 | Compilación y CUDA Graphs |

La configuración inicial usa FlashAttention (`FLASH_ATTN`). vLLM elige la versión del kernel según la GPU. El perfil de 40 GB conserva el checkpoint oficial descargando pesos a RAM. Está pensado para pruebas de compatibilidad y su velocidad depende del enlace CPU–GPU. Los perfiles son valores iniciales pendientes de medir en Cloudera. El modelo admite hasta 128K, pero el máximo efectivo depende de la memoria que quede al cargar el modelo y preparar la caché KV. [Ficha oficial](https://huggingface.co/mistralai/Magistral-Small-2509) · [Argumentos de vLLM 0.34](https://docs.vllm.ai/en/v0.34.0/cli/serve/)

## Configuración

Configura las variables en la Application y reinicia para aplicar cambios.

| Variable | Descripción |
| --- | --- |
| `MISTRAL_GPU_PROFILE` | `auto` por defecto. También acepta `a100` (detecta la memoria), `a100-40`, `a100-80` o `h100`. Un perfil explícito se valida contra la GPU asignada. |
| `MISTRAL_MAX_MODEL_LEN` | Contexto total por petición, incluida la salida. |
| `MISTRAL_MAX_NUM_SEQS` / `MISTRAL_MAX_BATCHED_TOKENS` | Concurrencia y presupuesto de tokens por lote. |
| `MISTRAL_ENFORCE_EAGER` | Usa `true` para diagnosticar fallos de compilación o captura de CUDA Graphs. |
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

## API y probador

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

## Diagnóstico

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
