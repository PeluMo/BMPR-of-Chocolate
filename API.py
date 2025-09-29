from fastapi import FastAPI #para criar a aplicação web
import pydantic  #para definir os modelos de dados
import skops.io as sio #para carregar o modelo salvo
import pandas as pd #para manipulação de dados

# Define como deve ser a entrada de dados
class entrada(pydantic.BaseModel):
    cocoa_percent: float 
    num_ingredients: float
    beans: int
    sugar: int
    sweetener: int
    cocoa_butter: int
    vanilla: int
    lecithin: int
    salt: int

# Cria a api
app = FastAPI()

# problemas de segurança ao carregar o modelo skops, dai foi preciso definir os "tipos confiáveis"
trusted_types = [
    'numpy.dtype',
    'numpy.float64', 
    'sklearn.preprocessing._data.StandardScaler',
    'sklearn.preprocessing._encoders.OneHotEncoder',
    'sklearn.compose._column_transformer.ColumnTransformer',
    'sklearn.neural_network._multilayer_perceptron.MLPRegressor',
    'sklearn.pipeline.Pipeline',
    'sklearn.neural_network._stochastic_optimizers.AdamOptimizer'
]
# Carrega o modelo treinado
try:
    model = sio.load(
        "mlp_chocolate_model.skops", 
        trusted=trusted_types
    )
except Exception as e:
    print(f"Erro ao carregar o modelo skops. Detalhes: {e}")
    model = None

# Função para fazer a predição
@app.post("/predict") #define o endpoint, isto é, a URL para acessar essa função na API
def predicao(data: entrada):
    # Verificação de erro
    if model is None:
        return {"error": "O modelo falhou ao carregar na inicialização da API. Verifique os logs do console."}
    # Começa a predição
    try:
        # dicionário para DataFrame
        df_entrada = pd.DataFrame({
            'cocoa_percent': [data.cocoa_percent],
            'num_ingredients': [data.num_ingredients],
            'Beans': [data.beans],
            'Sugar': [data.sugar],
            'Sweetener': [data.sweetener],
            'Cocoa_Butter': [data.cocoa_butter], 
            'Vanilla': [data.vanilla],
            'Lecithin': [data.lecithin],
            'Salt': [data.salt]
        })
        # Faz a predição 
        predicao = model.predict(df_entrada)[0]
        # Retorna o resultado
        return predicao
    
    # se tudo falhar retorna o erro
    except Exception as e:
        return {"error": str(e)}

