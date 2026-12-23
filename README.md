# LIME: explicación local de imágenes

Implementación didáctica de **LIME** (*Local Interpretable Model-agnostic Explanations*) para explorar las predicciones de un clasificador de imágenes de lobos y huskies.

El clasificador se entrena con un sesgo introducido intencionalmente: se seleccionaron imágenes de lobos con nieve y de huskies sin nieve. El objetivo es examinar si sus predicciones se apoyan en características del animal o en el fondo de la imagen.

## Notebooks

- **`train_model.ipynb`**: carga las imágenes de entrenamiento, construye y entrena el clasificador, muestra predicciones de validación y exporta el modelo.
- **`lime_manual_lobo.ipynb`**: explica la predicción para una imagen de lobo, mostrando las etapas intermedias.
- **`lime_manual_husky.ipynb`**: aplica el mismo procedimiento a una imagen de husky.
- **`lime_manual_multy.ipynb`**: explica una lista de imágenes y presenta una grilla final, con lobos y huskies separados por clase real.

## Modelo clasificador

La caja negra utiliza **GoogLeNet** preentrenada en ImageNet como extractor de características hasta la capa `maxpool1`. El extractor permanece congelado y sus activaciones alimentan un clasificador lineal con función sigmoide. La salida es **P(lobo)**.

Las imágenes se redimensionan, recortan y normalizan con la transformación asociada a los pesos preentrenados de GoogLeNet.

## Implementación de LIME

La explicación se construye para cada imagen mediante los siguientes pasos:

1. Segmentar la imagen en superpíxeles con **SLIC**.
2. Generar perturbaciones ocultando distintas regiones con un color gris.
3. Obtener la predicción del clasificador para cada imagen perturbada.
4. Calcular la distancia coseno a la representación de la imagen original y convertirla en un peso de proximidad.
5. Ajustar una regresión **Ridge ponderada** para aproximar las predicciones del clasificador en ese entorno.
6. Visualizar los superpíxeles según los coeficientes del modelo explicativo: verde favorece P(lobo) y rojo la reduce.

La lógica de LIME se implementa en las notebooks utilizando `scikit-image` y `scikit-learn`, sin utilizar el explicador de la librería LIME.

## Datos y configuración

La configuración se lee desde **`config_imagenet.yaml`**, en la raíz del repositorio. Allí se definen las rutas, las listas de IDs de entrenamiento y los parámetros de LIME, entre ellos la cantidad de perturbaciones, el número aproximado de superpíxeles, el color de máscara y el ancho del kernel.

La configuración contiene 50 IDs de entrenamiento por clase. Las imágenes corresponden a las clases *husky* y *timber wolf* de ImageNet y se organizan por partición y clase dentro de `imagenet_lobos_huskies`:

- `train/lobo` y `train/husky` para entrenamiento.
- `validation/lobo` y `validation/husky` para validación.

Las notebooks identifican cada imagen mediante un código de clase y un prefijo del nombre de archivo. En las notebooks individuales, la imagen a explicar se selecciona con `ID_IMAGEN`; en la notebook de varias imágenes se utiliza `IDS_IMAGENES`.

## Requisitos y ejecución

Se necesita un entorno de Python con Jupyter o VS Code y las siguientes dependencias:

- PyTorch y torchvision.
- NumPy, Pillow, PyYAML, scikit-image, scikit-learn y Matplotlib.
- IPython e ipywidgets para las visualizaciones interactivas.
- Graphviz y pydot para los gráficos de la arquitectura del modelo.

Abrir el repositorio con su directorio `.git` presente y ejecutar primero la notebook de entrenamiento. La primera carga de GoogLeNet puede requerir descargar los pesos preentrenados.

La carpeta `modelo` está excluida del repositorio por `.gitignore`: el modelo entrenado **no se distribuye**. Antes de ejecutar las notebooks de LIME, hay que entrenarlo y exportarlo a la ruta indicada por `model_path` en el YAML. Con la configuración adjunta, la ruta es `modelo/blackbox.pt2`; la carpeta debe existir antes de guardar el archivo.

Una vez exportado, ejecutar las celdas de la notebook de LIME elegida en orden. Las tablas interactivas permiten seleccionar una perturbación y observar los superpíxeles ocultos.

## Autores

Trabajo realizado por **Marco Elli**, **Marcos Federico Rios** y **Luis Suarez**.

## Referencia

Ribeiro, M. T., Singh, S. y Guestrin, C. (2016). [*“Why Should I Trust You?”: Explaining the Predictions of Any Classifier*](https://arxiv.org/abs/1602.04938).
