# Proyecto 4: Decoder-only con fuga de información

**Curso:** CC0C2 - Procesamiento del Lenguaje Natural  
**Workbook base:** Learner-Transformer-Workbook.xlsx (hojas Attention_Blank y Transformer_Blank)

---

## Objetivo

Demostrar por qué un decoder autoregresivo necesita **máscara causal** para aprender correctamente la tarea de predicción de siguiente token, y qué ocurre cuando hay **fuga de información**.

---

## Conceptos obligatorios implementados

1. **Decoder-only** — arquitectura que genera tokens secuencialmente sin encoder separado
2. **Autoregresión** — cada token se predice condicionado solo en los anteriores: p(w_t | w_<t)
3. **Siguiente token** — dado `[w1, w2, w3]` predecir `[w2, w3, w4]`
4. **Máscara causal** — matriz triangular de −∞ que impide atender a posiciones futuras
5. **Token futuro** — cualquier token en posición t' > t (bloqueado por la máscara)
6. **Fuga de información** — cuando el modelo ve tokens futuros durante entrenamiento
7. **Contexto** — tokens disponibles al predecir la posición t
8. **Logits** — scores sin normalizar antes del softmax (salida del modelo)
9. **Softmax** — convierte logits en distribución de probabilidad sobre vocabulario
10. **Cross-entropy** — pérdida que penaliza predicciones incorrectas
11. **Greedy decoding** — elegir el token con mayor probabilidad en cada paso
12. **Sampling** — muestrear de la distribución de probabilidad
13. **Temperatura** — parámetro que controla aleatoriedad del muestreo
14. **Repetición** — problema cuando el modelo genera loops
15. **Generalización** — capacidad de predecir en secuencias no vistas

---

## Arquitectura

```
Input tokens [B, T]
    ↓
Token Embedding (vocab_size → d_model=32) × √d_model
    ↓
+ Positional Encoding sinusoidal
    ↓
TransformerDecoder (2 capas, 4 cabeceras)
  · Self-attention con máscara causal (opcional)
  · Residual + LayerNorm
  · FFN position-wise
  · Residual + LayerNorm
    ↓
Linear projection (d_model → vocab_size)
    ↓
Logits [B, T, vocab_size]
```

---

## Variante experimental

**Línea base:** Decoder CON máscara causal correcta → aprende autoregresión  
**Fallo controlado:** Decoder SIN máscara causal → fuga de información → no aprende la tarea real

---

## Workbook completado

**Hoja:** `Proyecto4_Causal` en `Learner-Transformer-Workbook-P4.xlsx`

**Secciones:**
1. Scores ANTES de máscara: S = Q @ K^T / sqrt(dk)
2. Máscara causal: triángulo superior = −∞, resto = 0
3. Scores CON máscara: S_masked = S + mask
4. Softmax SIN máscara (ve el futuro)
5. Softmax CON máscara (solo pasado + presente)
6. Observaciones sobre fuga de información

**Ejemplo:** 4 tokens `[<BOS>, the, dog, runs]`  
Muestra cómo la máscara convierte los pesos futuros en 0 tras el softmax.

---

## Evidencia interna del modelo

- **Matrices de atención:** figura `matrices_atencion.png` muestra diferencia con/sin máscara
- **Curvas de entrenamiento:** train/val loss y accuracy para ambos modelos
- **Generación de texto:** ejemplos de greedy decoding con/sin máscara
- **Cálculo del workbook:** reproduce scores, máscara y softmax con valores del modelo

---

## Resultados clave

| Modelo | Comportamiento |
|---|---|
| CON máscara | Matriz de atención triangular inferior · aprende p(w_t \| w_<t) · generaliza |
| SIN máscara | Matriz de atención simétrica · ve el futuro · accuracy train alta pero no aprende |

---

## Conexión con el curso

- **Cuaderno 10:** `generate_square_subsequent_mask()` para seq2seq
- **Cuaderno 9:** positional encoding sinusoidal
- **Cuaderno 7:** mecánica de self-attention Q @ K^T
- **Workbook Attention_Blank:** cálculo de scores, softmax, pesos
- **Workbook Transformer_Blank:** bloque decoder completo

---

## Archivos del proyecto

```
proyecto4/
├── proyecto4_UNDA.ipynb          # Notebook principal
├── Learner-Transformer-Workbook.xlsx  # Workbook con hoja atencion_Causal
├── README.md                       # Este archivo
├── mascara_causal.png              # Visualización de la máscara
├── matrices_atencion.png           # Atención con/sin máscara
├── curvas_entrenamiento.png        # Loss y accuracy
└── workbook_atencion_causal.png    # Visualización del cálculo manual
```

---

## Preguntas conceptuales respondidas

Las 7 preguntas obligatorias están respondidas en el notebook con ejemplos numéricos del experimento.

---

## Limitaciones

1. Vocabulario pequeño (62 tokens) y corpus sintético
2. Solo 2 capas de decoder (modelos reales usan 12–96)
3. Dataset reducido (~100 ejemplos)
4. No se evaluó perplexity ni métricas de lenguaje avanzadas

---

## Qué demuestra este proyecto

**La máscara causal es el mecanismo central que permite al Transformer aprender autoregresión correctamente.**

Sin ella, el modelo ve tokens futuros durante entrenamiento → hace trampa copiando directamente → no aprende la distribución real del lenguaje → falla en generación.

Este es el fundamento de todos los modelos tipo GPT.
