# Magistral Small 1.2 · Cloudera AI Workbench

**Una GPU · vLLM 0.34.0 / CUDA 12.9 · API compatible con OpenAI**

Sirve el checkpoint oficial `mistralai/Magistral-Small-2509` (24B, BF16) con entrada de texto e imagen, razonamiento, llamadas a funciones y streaming SSE. La portada incluye un probador y muestra el JSON de cada petición junto con su respuesta.

## Instalar en Cloudera

1. Crea un proyecto desde este repositorio y ejecuta `app.py` en la sección **Applications**.
2. Elige un Runtime **NVIDIA GPU Edition con Python 3.11** y asigna **una GPU completa**, A100 o H100. Como punto de partida, asigna 8 vCPU, 64 GiB de RAM del host y 100 GiB de disco persistente para el modelo y las dependencias.
3. Deja `MISTRAL_GPU_PROFILE=auto` o introduce el perfil elegido. Cloudera aporta `CDSW_APP_PORT`; el servidor escucha en `127.0.0.1` en ese puerto. Se admite también la ejecución por celdas que usa el Runtime de Cloudera.
4. Espera al arranque del servidor. Abre la URL de la Application y prueba un mensaje de texto. Después prueba una imagen y la opción **Probar llamada a una función** con «Consulta el estado del pedido A123».

El instalador crea un virtualenv aislado para la versión de Python y vLLM, instala el wheel CUDA con sus dependencias y verifica la GPU y `vllm._C`. El primer arranque descarga también los pesos. Los siguientes reutilizan el entorno y la caché de modelos si permanecen en almacenamiento persistente.

```mermaid
flowchart LR
  A[Cloudera ejecuta app.py] --> B[Instalación aislada de vLLM]
  B --> C[Detección y selección de GPU]
  C --> D[Magistral Small 1.2]
  D --> E[API OpenAI y SSE]
  D --> F[Probador de texto e imagen]
```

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
| `VLLM_VERSION` / `VLLM_WHEEL_URL` / `PYTORCH_INDEX_URL` | Versión o wheel CUDA para redes con mirror. El proyecto espera CUDA 12.9. |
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

| Síntoma | Qué revisar |
| --- | --- |
| GPU no visible o `Failed to infer device type` | Confirma que la Application tenga una GPU asignada y comprueba `nvidia-smi` en el mismo Runtime. |
| `vllm._C` no carga | Revisa que el wheel corresponda a Linux, al Runtime y a la versión CUDA del entorno. Comprueba el driver NVIDIA. |
| Memoria GPU insuficiente | Reduce el contexto y luego las secuencias o los tokens por lote. En A100 de 40 GB confirma el perfil y la RAM disponible. |
| Fallo al compilar en H100 | Prueba `MISTRAL_ENFORCE_EAGER=true` para verificar el arranque. Comprueba el toolchain antes de volver a activar la compilación. |
| La respuesta solo contiene razonamiento o acaba en `length` | Aumenta `max_tokens` dejando espacio para el mensaje dentro del contexto. |

El instalador desactiva por defecto los caminos de DeepGEMM y el sampler FlashInfer para evitar el problema de NVCC observado en Cloudera. [Instalación CUDA de vLLM](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/)
