# Proyecto Integrador M2 — Pipeline RAG con OpenAI y ChromaDB

Sistema de **Retrieval-Augmented Generation (RAG)** que responde preguntas sobre un documento
de preguntas frecuentes (FAQ) usando embeddings de OpenAI y búsqueda vectorial con ChromaDB.

---

## Setup

### Requisitos

- Python **3.10+**
- Una `OPENAI_API_KEY` válida

### Instalación

```bash
# 1. Clona o accede al directorio del proyecto
cd proyecto-integrador-m2

# 2. Crea y activa un entorno virtual
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

# 3. Instala las dependencias
pip install -r requirements.txt

# 4. Configura tu API key
cp .env.example .env
# Edita .env y reemplaza "your-openai-api-key-here" con tu clave real
```

### Configuración de API key

```bash
# Opción A: variable de entorno directa
export OPENAI_API_KEY=sk-...

# Opción B: archivo .env (recomendado)
echo "OPENAI_API_KEY=sk-..." >> .env
```

---

## Uso

### 1. Construir el índice vectorial

Ejecuta este script **una sola vez** (o cuando cambies el documento fuente).
Carga el FAQ, lo divide en chunks, genera embeddings y persiste el índice en `vector_db/`.

```bash
python src/build_index.py
```

Salida esperada:

```
============================================================
  PIPELINE DE INDEXACIÓN RAG — ProyectoHub FAQ
============================================================
[1/4] Cargando documento: .../data/faq_document.txt
      1 documento(s) cargado(s), 9,XXX caracteres totales
[2/4] Dividiendo en chunks...
      XX chunks generados
[3/4] Generando embeddings y construyendo vector store...
      Modelo de embeddings: text-embedding-3-small
      Vector store persistido en: .../vector_db
[4/4] Guardando metadatos de chunks en JSON...
      Metadatos guardados en: .../vector_db/chunks_metadata.json
============================================================
  Índice construido exitosamente.
  Total de chunks indexados: XX
============================================================
```

### 2. Consultar el sistema RAG

```bash
# Pasando la pregunta como argumento
python src/query.py "¿Cuáles son los planes de precios?"

# Modo interactivo (sin argumento)
python src/query.py
```

Ejemplo de salida JSON:

```json
{
  "user_question": "¿Cuáles son los planes de precios?",
  "system_answer": "ProyectoHub ofrece cuatro planes...",
  "chunks_related": [
    {
      "chunk_id": 0,
      "content": "...",
    }
  ]
}
```

### Guardar la respuesta en un archivo

```bash
python src/query.py "¿Cómo activo la autenticación de dos factores?" > outputs/mi_respuesta.json
```
---

## Estructura del proyecto

```
proyecto-integrador-m2/
├── data/
│   └── faq_document.txt       # Documento FAQ fuente (≥1000 palabras)
├── src/
│   ├── build_index.py         # Pipeline de indexación (carga → chunks → embeddings → ChromaDB)
│   └── query.py               # Pipeline de consultas (pregunta → retrieval → LLM → JSON)
├── tests/
│   ├── conftest.py            # Agrega src/ al path para importar los módulos en las pruebas
│   ├── test_build_index.py    # Pruebas unitarias del pipeline de indexación
│   └── test_query.py          # Pruebas unitarias del pipeline de consultas
├── outputs/
│   └── sample_queries.json    # Ejemplos de consulta-respuesta en el formato de salida
├── vector_db/                 # Generado automáticamente por build_index.py
│   ├── chroma.sqlite3         # Base de datos vectorial ChromaDB
│   └── chunks_metadata.json   # Metadatos de todos los chunks indexados
├── .env.example               # Plantilla de variables de entorno
├── .env                       # Variables de entorno reales (no subir a git)
├── requirements.txt           # Dependencias Python
└── README.md                  # Este archivo
```

---

## Decisiones técnicas

### Estrategia de chunking

Se utiliza `RecursiveCharacterTextSplitter` de LangChain con los siguientes parámetros:

| Parámetro       | Valor | Razón                                                               |
|-----------------|-------|---------------------------------------------------------------------|
| `chunk_size`    | 500   | Equilibrio entre contexto suficiente y precisión del retrieval      |
| `chunk_overlap` | 100   | Evita cortar información entre chunks consecutivos (20% de overlap) |
| `separators`    | `["\n\n", "\n", ". ", ", ", " ", ""]` | Jerarquía natural: párrafos > líneas > oraciones |

El splitter intenta respetar los límites naturales del texto (párrafos y oraciones) antes de
partir por caracteres arbitrarios, lo que produce chunks semánticamente más coherentes.

### Generación de embeddings

Se usa `OpenAIEmbeddings` con el modelo `text-embedding-3-small` (configurable via `EMBEDDING_MODEL`).
Este modelo ofrece un excelente equilibrio costo-rendimiento para búsqueda semántica en español,
con una dimensionalidad de 1,536 dimensiones por vector.

### Método de búsqueda vectorial

Usamos `similarity_search` de Chroma (k-NN por similitud coseno, k=3) porque el usuario no
siempre pregunta con las mismas palabras que usa el FAQ, y una búsqueda por texto exacto se
quedaría corta. Los embeddings agarran el significado, no el texto literal, así que encuentran
el chunk correcto aunque esté parafraseado. k=3 es el punto medio: ni tan poco que se quede
corto de contexto, ni tan alto que le metamos ruido innecesario al prompt del LLM. Y como Chroma
persiste los vectores en disco, el índice se genera una sola vez y se consulta las veces que
sea sin volver a pagar el costo de los embeddings.

### Arquitectura RAG

```
Pregunta → Embedding (text-embedding-3-small)
         → Búsqueda k-NN en ChromaDB (k=3)
         → Recuperación de chunks relevantes
         → Construcción de prompt con contexto
         → Generación con ChatOpenAI (gpt-4o-mini)
         → Respuesta en JSON estructurado
```

---

## Pruebas

El proyecto incluye pruebas unitarias con `pytest` en `tests/` para `build_index.py` y `query.py`.

### Ejecutar toda la suite

```bash
python -m pytest
```

### Ejecutar un archivo específico

```bash
python -m pytest tests/test_build_index.py
python -m pytest tests/test_query.py
```

### Ejecutar una prueba específica

```bash
python -m pytest tests/test_query.py::test_load_vector_store_missing_raises -v
```

### Ver la salida detallada

```bash
python -m pytest -v
```

### Justificación
El uso de chunking `RecursiveCharacterTextSplitter` es por el tipo de documento de preguntas frecuentes ya viene segmentado en unidades (pregunta + respuesta), es más simple y determinista, el tamaño del chunk porque la cantidad abarca la pregunta y su respuesta, el tamaño del overlap para que conserve el contexto previo de un corte para evitar perder información clave.
Usamos `similarity_search` de Chroma porque el usuario no siempre pregunta con las mismas palabras que usa el FAQ, y una búsqueda por texto exacto se quedaría corta. Los embeddings agarran el significado, no el texto literal, así que encuentran el chunk correcto.