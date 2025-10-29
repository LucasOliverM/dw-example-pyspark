# etl_exemplo.py
# Autor: Comet Assistant
# Descrição: Pipeline ETL simples em PySpark para fins didáticos e portfólio.
# Objetivo: Demonstrar Extração, Transformação e Carga em um modelo dimensional (Star Schema).
# Tecnologias: Python 3.x, PySpark.
# Como executar localmente:
#   spark-submit etl_exemplo.py --input data/ --output_dw output/dw --output_gold output/gold
# Observação: Este script gera dados de exemplo (seed) se a pasta de entrada estiver vazia.

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T
from datetime import datetime
import argparse
import os

# --------------------------------------------------------------------------------------
# 1) Configuração do Spark
# --------------------------------------------------------------------------------------

def create_spark(app_name: str = "dw-exemplo-pyspark") -> SparkSession:
    """Cria uma SparkSession com configs amigáveis para desenvolvimento local."""
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "1")  # facilita depuração e arquivos menores
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .getOrCreate()
    )

# --------------------------------------------------------------------------------------
# 2) Geração de dados de exemplo (opcional)
# --------------------------------------------------------------------------------------

CUSTOMER_SCHEMA = T.StructType([
    T.StructField("customer_id", T.IntegerType(), False),
    T.StructField("nome", T.StringType(), True),
    T.StructField("email", T.StringType(), True),
    T.StructField("cidade", T.StringType(), True),
    T.StructField("estado", T.StringType(), True),
])

PRODUCT_SCHEMA = T.StructType([
    T.StructField("product_id", T.IntegerType(), False),
    T.StructField("produto", T.StringType(), True),
    T.StructField("categoria", T.StringType(), True),
    T.StructField("preco", T.DoubleType(), True),
])

SALES_SCHEMA = T.StructType([
    T.StructField("sale_id", T.IntegerType(), False),
    T.StructField("customer_id", T.IntegerType(), True),
    T.StructField("product_id", T.IntegerType(), True),
    T.StructField("quantidade", T.IntegerType(), True),
    T.StructField("valor_total", T.DoubleType(), True),
    T.StructField("data_venda", T.StringType(), True),  # ISO date string
])


def seed_example_data(spark: SparkSession, input_dir: str) -> None:
    """Cria dados CSV simples caso não existam arquivos no diretório de entrada.
    - clientes.csv
    - produtos.csv
    - vendas.csv
    """
    os.makedirs(input_dir, exist_ok=True)

    # Verifica se já existem arquivos, para evitar sobrescrever
    if any(fname.endswith('.csv') for fname in os.listdir(input_dir)):
        return

    customers = [
        (1, "Ana Silva", "ana.silva@example.com", "São Paulo", "SP"),
        (2, "Bruno Lima", "bruno.lima@example.com", "Rio de Janeiro", "RJ"),
        (3, "Carla Souza", "carla.souza@example.com", "Belo Horizonte", "MG"),
    ]

    products = [
        (101, "Notebook X", "Eletrônicos", 4500.0),
        (102, "Mouse Óptico", "Acessórios", 80.0),
        (103, "Teclado Mecânico", "Acessórios", 350.0),
    ]

    sales = [
        (1001, 1, 101, 1, 4500.0, "2025-10-01"),
        (1002, 1, 102, 2, 160.0, "2025-10-02"),
        (1003, 2, 103, 1, 350.0, "2025-10-02"),
        (1004, 3, 101, 1, 4500.0, "2025-10-03"),
    ]

    df_c = spark.createDataFrame(customers, schema=CUSTOMER_SCHEMA)
    df_p = spark.createDataFrame(products, schema=PRODUCT_SCHEMA)
    df_s = spark.createDataFrame(sales, schema=SALES_SCHEMA)

    df_c.coalesce(1).write.mode("overwrite").option("header", True).csv(os.path.join(input_dir, "clientes"))
    df_p.coalesce(1).write.mode("overwrite").option("header", True).csv(os.path.join(input_dir, "produtos"))
    df_s.coalesce(1).write.mode("overwrite").option("header", True).csv(os.path.join(input_dir, "vendas"))

# --------------------------------------------------------------------------------------
# 3) Extração (E do ETL)
# --------------------------------------------------------------------------------------


def extract_data(spark: SparkSession, input_dir: str) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Lê arquivos CSV de clientes, produtos e vendas com schemas explícitos."""
    clientes_path = os.path.join(input_dir, "clientes")
    produtos_path = os.path.join(input_dir, "produtos")
    vendas_path = os.path.join(input_dir, "vendas")

    df_clientes = (
        spark.read.format("csv").option("header", True).schema(CUSTOMER_SCHEMA).load(clientes_path)
    )

    df_produtos = (
        spark.read.format("csv").option("header", True).schema(PRODUCT_SCHEMA).load(produtos_path)
    )

    df_vendas = (
        spark.read.format("csv").option("header", True).schema(SALES_SCHEMA).load(vendas_path)
    )

    return df_clientes, df_produtos, df_vendas

# --------------------------------------------------------------------------------------
# 4) Transformação (T do ETL) - Modelagem Dimensional (Star Schema)
# --------------------------------------------------------------------------------------


def build_dim_calendar(spark: SparkSession, df_sales: DataFrame) -> DataFrame:
    """Cria dimensão de tempo (dim_tempo) a partir de datas presentes em vendas.
    - Chave substituta: sk_data (inteiro AAAAMMDD)
    - Atributos: data, ano, mes, dia, dia_semana, nome_mes
    """
    df_dates = df_sales.select(F.to_date("data_venda").alias("data")).dropna().distinct()

    df_dim_tempo = (
        df_dates
        .withColumn("sk_data", F.date_format("data", "yyyyMMdd").cast("int"))
        .withColumn("ano", F.year("data"))
        .withColumn("mes", F.month("data"))
        .withColumn("dia", F.dayofmonth("data"))
        .withColumn("dia_semana", F.date_format("data", "E"))
        .withColumn("nome_mes", F.date_format("data", "MMMM"))
        .select("sk_data", "data", "ano", "mes", "dia", "dia_semana", "nome_mes")
        .orderBy("data")
    )
    return df_dim_tempo


def transform_to_star_schema(df_clientes: DataFrame, df_produtos: DataFrame, df_vendas: DataFrame, spark: SparkSession) -> dict:
    """Transforma dados normalizados em modelo estrela com dimensões e fato.
    Tabelas geradas:
      - dim_cliente (chave natural = customer_id)
      - dim_produto (chave natural = product_id)
      - dim_tempo (chave substituta = sk_data)
      - fato_vendas (FKs: customer_id, product_id, sk_data)
    Boas práticas aplicadas:
      - Tipos corretos, padronização de colunas, limpeza básica e consistência de IDs.
    """
    # Limpeza e padronização leves
    df_clientes_t = (
        df_clientes
        .withColumn("nome", F.initcap(F.col("nome")))
        .withColumn("email", F.lower(F.col("email")))
        .withColumn("cidade", F.initcap(F.col("cidade")))
        .withColumn("estado", F.upper(F.col("estado")))
    )

    df_produtos_t = (
        df_produtos
        .withColumn("produto", F.initcap("produto"))
        .withColumn("categoria", F.initcap("categoria"))
        .withColumn("preco", F.col("preco").cast(T.DoubleType()))
    )

    df_vendas_t = (
        df_vendas
        .withColumn("quantidade", F.col("quantidade").cast(T.IntegerType()))
        .withColumn("valor_total", F.col("valor_total").cast(T.DoubleType()))
        .withColumn("data", F.to_date("data_venda"))
        .dropna(subset=["customer_id", "product_id", "data"])  # integridade referencial básica
    )

    # Dimensão tempo
    dim_tempo = build_dim_calendar(spark, df_vendas_t)

    # Dimensões (mantemos chave natural para simplicidade didática)
    dim_cliente = df_clientes_t.select("customer_id", "nome", "email", "cidade", "estado").dropDuplicates(["customer_id"])
    dim_produto = df_produtos_t.select("product_id", "produto", "categoria", "preco").dropDuplicates(["product_id"])

    # Fato: join com sk_data
    fato_vendas = (
        df_vendas_t
        .join(dim_tempo.select("sk_data", F.col("data").alias("data_dim")), df_vendas_t.data == F.col("data_dim"), "left")
        .drop("data_dim")
        .select(
            "sale_id",
            "customer_id",
            "product_id",
            "sk_data",
            "quantidade",
            "valor_total",
        )
    )

    # Métricas derivadas (ex.: preço médio por item na linha)
    fato_vendas = fato_vendas.withColumn("preco_medio_item", F.when(F.col("quantidade") > 0, F.col("valor_total") / F.col("quantidade")).otherwise(F.lit(None)))

    return {
        "dim_cliente": dim_cliente,
        "dim_produto": dim_produto,
        "dim_tempo": dim_tempo,
        "fato_vendas": fato_vendas,
    }

# --------------------------------------------------------------------------------------
# 5) Carga (L do ETL)
# --------------------------------------------------------------------------------------


def load_star_schema(tables: dict, output_dw: str) -> None:
    """Persiste as tabelas dimensionais e fato em formato Parquet (Data Warehouse - camada silver)."""
    for name, df in tables.items():
        path = os.path.join(output_dw, name)
        df.write.mode("overwrite").parquet(path)


def create_gold_views(spark: SparkSession, tables: dict, output_gold: str) -> None:
    """Exemplo de camada gold: agregações prontas para consumo analítico/BI."""
    fato = tables["fato_vendas"]
    dim_prod = tables["dim_produto"]
    dim_temp = tables["dim_tempo"]

    # Exemplo 1: Receita diária
    receita_diaria = (
        fato.join(dim_temp, "sk_data")
            .groupBy("data", "ano", "mes")
            .agg(F.round(F.sum("valor_total"), 2).alias("receita"))
            .orderBy("data")
    )

    # Exemplo 2: Top produtos por receita
    top_produtos = (
        fato.join(dim_prod, "product_id")
            .groupBy("product_id", "produto", "categoria")
            .agg(
                F.sum("quantidade").alias("qtde"),
                F.round(F.sum("valor_total"), 2).alias("receita"),
            )
            .orderBy(F.col("receita").desc())
    )

    receita_diaria.write.mode("overwrite").parquet(os.path.join(output_gold, "receita_diaria"))
    top_produtos.write.mode("overwrite").parquet(os.path.join(output_gold, "top_produtos"))

# --------------------------------------------------------------------------------------
# 6) Orquestração do pipeline
# --------------------------------------------------------------------------------------


def run_pipeline(input_dir: str, output_dw: str, output_gold: str) -> None:
    spark = create_spark()

    # Gera dados de exemplo caso não existam
    seed_example_data(spark, input_dir)

    # Extração
    df_clientes, df_produtos, df_vendas = extract_data(spark, input_dir)

    # Transformação (modelo estrela)
    tables = transform_to_star_schema(df_clientes, df_produtos, df_vendas, spark)

    # Carga
    load_star_schema(tables, output_dw)
    create_gold_views(spark, tables, output_gold)

    # Pequena amostra de saída no console (didático)
    print("\nDimensão Tempo (amostra):")
    tables["dim_tempo"].show(5, truncate=False)

    print("\nFato Vendas (amostra):")
    tables["fato_vendas"].show(5, truncate=False)

    spark.stop()


# --------------------------------------------------------------------------------------
# 7) Execução via CLI
# --------------------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="ETL simples em PySpark - Modelo Estrela")
    parser.add_argument("--input", dest="input_dir", default="data", help="Diretório de entrada com subpastas clientes/produtos/vendas (CSV)")
    parser.add_argument("--output_dw", dest="output_dw", default="output/dw", help="Diretório de saída para camada DW (parquet)")
    parser.add_argument("--output_gold", dest="output_gold", default="output/gold", help="Diretório de saída para camada GOLD (parquet)")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = datetime.now()
    print(f"Iniciando pipeline às {t0:%Y-%m-%d %H:%M:%S}")
    run_pipeline(args.input_dir, args.output_dw, args.output_gold)
    t1 = datetime.now()
    print(f"Finalizado às {t1:%Y-%m-%d %H:%M:%S} | Duração: {t1 - t0}")


if __name__ == "__main__":
    main()
