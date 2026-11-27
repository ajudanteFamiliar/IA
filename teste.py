import os
import time
import unittest
from unittest.mock import patch

from ajudante_familiar_ia import (
    gerar_resumo_ia,
    montar_prompt,
    recuperar_contexto_rag,
)


class TesteAjudanteFamiliarIA(unittest.TestCase):
    def test_01_rag_recupera_documentos_relevantes(self):
        """Valida se o RAG recupera diretrizes alinhadas ao tema consultado."""
        docs = recuperar_contexto_rag("medicamentos rotina alimentação hidratação")
        ids = [d["id"] for d in docs]
        self.assertGreater(len(ids), 0)
        self.assertTrue(
            any(doc_id in ids for doc_id in ["doc_01", "doc_02", "doc_03"])
        )

    def test_02_entrada_representativa_rotina_completa(self):
        """Cenário positivo: rotina completa de medicamentos, atividades e alimentação."""
        rotina_completa = {
            "medicamentos": ["Losartana 50mg - 08:00 (1 comprimido)"],
            "atividades": ["Caminhada leve por 15 minutos", "Leitura por 20 minutos"],
            "alimentacao": [
                "Café da manhã: 1 pão francês com manteiga e 1 xícara de café",
                "Almoço: arroz, feijão, frango grelhado e salada",
            ],
        }

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            inicio = time.perf_counter()
            resultado = gerar_resumo_ia(rotina_completa)
            duracao_ms = (time.perf_counter() - inicio) * 1000

        self.assertIn("resumo", resultado)
        self.assertIn("fontes_rag", resultado)
        self.assertGreater(len(resultado["fontes_rag"]), 0)
        self.assertLess(duracao_ms, 2000)

    def test_03_entrada_parcial_sem_alimentacao_registrada(self):
        """Cenário de lacuna de dados: alimentação vazia não deve ser inventada."""
        rotina_parcial = {
            "medicamentos": ["Vitamina D - 10:00 (1 gota)"],
            "atividades": ["Bingo por 1 hora"],
            "alimentacao": [],
        }

        docs = recuperar_contexto_rag("medicamentos atividades alimentação")
        prompt = montar_prompt(rotina_parcial, docs)
        self.assertIn("Nenhuma refeição registrada", prompt)
        self.assertIn("Não invente dados ausentes", prompt)

    def test_04_falha_api_gera_fallback_seguro_sem_expor_erro(self):
        """Cenário de falha: erro na chamada externa retorna fallback controlado."""
        rotina = {
            "medicamentos": ["Medicamento X - 14:00"],
            "atividades": [],
            "alimentacao": [],
        }

        with patch.dict(os.environ, {"GEMINI_API_KEY": "chave_simulada_teste"}, clear=False):
            with patch("google.genai.Client", side_effect=RuntimeError("Falha de rede simulada")):
                resultado = gerar_resumo_ia(rotina)

        self.assertEqual(resultado["status"], "fallback_erro")
        self.assertIn("resumo", resultado)
        self.assertNotIn("chave_simulada_teste", str(resultado))
        self.assertNotIn("Traceback", str(resultado))


if __name__ == "__main__":
    unittest.main(verbosity=2)
