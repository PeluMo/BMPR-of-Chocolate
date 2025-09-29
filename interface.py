import streamlit as st # Biblioteca principal do Streamlit
from PIL import Image # Biblioteca para manipulação de imagens
import API # Importa o módulo API, que contém a lógica de predição

# A função para chamar a API de predição
def predict_rating(data):
    entrada = API.entrada(**data) 
    return API.predicao(entrada)
    
# Título  e descrição
st.markdown("<h1 style='text-align: center;'>BMPR of Chocolate</h1>", unsafe_allow_html=True) 
st.markdown("<p style='text-align: center;'>Best Massive Predict Rating of Chocolate</p>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Bem-vindo! O uso de IA também pode ser doce como chocolate! 🍫</p>", unsafe_allow_html=True)
st.markdown("---")

# Explicação do aplicativo
st.subheader("Prever a Avaliação de uma Nova Barra de Chocolate")
st.write("Insira os detalhes da barra de chocolate para obter a previsão de nota.")

# Declaração da lista de seleção 
ingredients_options = ['B', 'C', 'L', 'S*', 'Sa', 'S', 'V']

# Declaração da lista de ingredientes para legenda
ingredients_legend = {
    'B': 'Beans (Cacau)',
    'S': 'Sugar (Açúcar)',
    'C': 'Cocoa Butter (Manteiga de Cacau)',
    'S*': 'Sweetener (Adoçante)',
    'V': 'Vanilla (Baunilha)',
    'L': 'Lecithin (Lecitina)',
    'Sa': 'Salt (Sal)'
}

# apartir do "with" o formulário é criado
with st.form(key='prediction_form'): 
    #Título do formulário
    st.write("### Dados da Barra de Chocolate") 
    # Slider do percentual de cacau
    cocoa_percent = st.slider( 
        "Percentual de Cacau (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        step=0.5
    )
    # Número de ingredientes
    num_ingredients = st.number_input(
        "Número de Ingredientes",
        min_value=1,
        max_value=7,
        value=3
    )
    # Print dos ingredientes com legenda
    st.markdown("---")
    st.write("### Ingredientes")
    st.markdown("Selecione os ingredientes presentes na barra:")

    st.write("**Legenda:**")
    for key, value in ingredients_legend.items():
        st.markdown(f"**{key}**: {value}")

    # Seleção dos ingredientes
    ingredients = st.multiselect(
        "Ingredientes",
        options=ingredients_options
    )
    # Botão de submissão
    submit_button = st.form_submit_button(label='Prever Nota')

# Definição do botão
if submit_button:
    # Coleta todos os dados de entrada
    user_data = {
        "cocoa_percent": cocoa_percent,
        "num_ingredients": num_ingredients,
        "beans": 1 if 'B' in ingredients else 0,
        "sugar": 1 if 'S' in ingredients else 0,
        "sweetener": 1 if 'S*' in ingredients else 0,
        "cocoa_butter": 1 if 'C' in ingredients else 0,
        "vanilla": 1 if 'V' in ingredients else 0,
        "lecithin": 1 if 'L' in ingredients else 0,
        "salt": 1 if 'Sa' in ingredients else 0,
    }

    # Exibe os dados que foram enviados para a API
    st.write("Dados de entrada para a predição:")
    st.json(user_data)

    # Chama a função de predição 
    predicted_rating = predict_rating(user_data)
    if isinstance(predicted_rating, dict) and "error" in predicted_rating:
        st.error(f"Erro na predição (API falhou): {predicted_rating['error']}")
        #st.warning("Verifique se o servidor Uvicorn da API está rodando e se o modelo foi carregado corretamente.")
    
    else:
        # Exibe o resultado da predição
        if predicted_rating >= 4.0:
            st.success(f"A nota prevista para esta barra de chocolate é: **{predicted_rating}** (Outstanding)")
        elif predicted_rating >= 3.5:
            st.success(f"A nota prevista para esta barra de chocolate é: **{predicted_rating}** (Highly Recommended)")
        elif predicted_rating >= 3.0:
            st.success(f"A nota prevista para esta barra de chocolate é: **{predicted_rating}** (Recommended)")
        elif predicted_rating >= 2.0:
            st.success(f"A nota prevista para esta barra de chocolate é: **{predicted_rating}** (Disappointing)")
        else:
            st.success(f"A nota prevista para esta barra de chocolate é: **{predicted_rating}** (Unpleasant)")

# Desenho dos integrantes do grupo
st.markdown("---")
image = Image.open('image.png')
st.image(image, caption='Chocolate é a resposta! 🍫')
