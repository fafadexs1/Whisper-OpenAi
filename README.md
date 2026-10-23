# Whisper da Dialogy: faster-whisper 1.2.1

Servico independente, versionado neste repositorio. Usa `BatchedInferencePipeline`,
`batch_size=8`, CPU `int8`, modelo multilíngue `turbo`, 6 threads e um processo de
inferencia. A versao esta fixada em `requirements.txt`; nao usa `latest` ou `master`.
Referencia: [release 1.2.1](https://github.com/SYSTRAN/faster-whisper/releases/tag/v1.2.1)
e [API dessa versao](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py).

## O que muda

- `POST /v1/jobs` salva o audio e um job SQLite em volume persistente e responde
  imediatamente com `202`. `GET /v1/jobs/{id}` consulta o andamento/resultado.
- A inferencia roda em um processo separado. Um audio longo nao bloqueia HTTP,
  health check ou novos uploads. A fila executa um audio por vez para limitar RAM.
- Conteudo, idioma, opcoes, modelo e escopo determinam o ID: pedidos repetidos
  recuperam o job existente. A Dialogy inclui workspace/mensagem no escopo.
- Interrupcoes retomam automaticamente com ate 3 tentativas. Um processo travado
  por mais de 2 horas e encerrado pelo supervisor; a tentativa e recuperada em
  um novo processo. Erros definitivos de audio/ausencia de fala sao informados.
- Audios de jobs finalizados sao removidos. Resultados ficam disponiveis por
  7 dias; limpeza periodica remove os expirados. Limite de upload: 100 MiB.
  A fila aceita ate 100 jobs e 2 GiB de audio pendente, retornando `503` quando cheia.
- O player da Dialogy acompanha com chamadas curtas e guarda um token assinado
  no navegador. Ao reabrir a conversa, retoma o acompanhamento. Falhas temporarias
  de rede sao repetidas; resultado concluido e salvo em `messages.transcription`
  quando consultado pela Dialogy. Cada consulta verifica permissao do workspace.
- `/v1/transcribe` continua disponivel para clientes antigos, mas mantem a
  conexao aberta. Novos clientes devem usar jobs para evitar limites de proxies.

## Implantacao

**Implante este servico antes da nova versao da Dialogy.** A API antiga 1.1.1
na VPS nao possui `/v1/jobs`. Enviar somente a imagem da Dialogy nao atualiza o Whisper.

1. Na raiz do repositorio `Whisper-OpenAi`, copie `.env.example` para `.env` e configure
   `WHISPER_API_KEY` com o mesmo segredo usado na Dialogy. Nao envie `.env` ao Git.
2. Execute `docker compose up -d --build` nessa pasta. No EasyPanel, use a raiz
   deste repositorio como contexto do build/Compose. Aponte o dominio existente para a porta 8123.
   Se substituir o Compose existente, preserve a rede externa/alias gerenciados
   pelo EasyPanel e o volume do cache de modelos. Nao mantenha dois servicos na mesma porta.
3. Preserve **ambos** os volumes: `whisper-cache` e `whisper-jobs`. No primeiro
   inicio, o worker baixa o modelo se nao estiver no cache. `/health` retorna 503
   enquanto carrega e 200 quando pronto. `/live` confirma que HTTP esta ativo.
4. Na Dialogy, mantenha `WHISPER_BASE_URL` apontando para esse servico e
   `WHISPER_API_KEY` igual. O Compose raiz repassa as novas variaveis ao app/workers.
   Publique a imagem da Dialogy e dos workers com o codigo atualizado.
5. Valide com o smoke abaixo antes de considerar a atualizacao concluida.

Nao aumente `uvicorn --workers`: cada instancia criaria um modelo/consumidor
adicional. Para a VPS compartilhada de 10 vCPUs/32 GiB, o Compose limita este
servico a 6 CPUs/8 GiB. `batch_size=8` usa mais RAM; o tempo real precisa ser
medido nessa VPS, principalmente com outros servicos concorrentes.

## Configuracao da Dialogy

| Variavel | Padrao | Uso |
| --- | --- | --- |
| `WHISPER_REQUEST_TIMEOUT_MS` | 60000 | Limite de cada upload/consulta HTTP ao Whisper |
| `WHISPER_JOB_WAIT_TIMEOUT_MS` | 10800000 | Espera total dos consumidores de servidor, incluindo fila |
| `WHISPER_ASYNC_JOBS_ENABLED` | true | Jobs para consumidores de servidor/autopilot |
| `WHISPER_TIMEOUT_MS` | 600000 | Chamada legada quando o modo assincrono de servidor e desativado |

O inbox sempre usa jobs. A flag de compatibilidade de servidor nao substitui
a atualizacao do servico Whisper. Os limites totais nao apagam o job: o resultado
pode ser recuperado numa nova consulta, dentro do periodo de retencao.

## Verificacao

Testes sem download de modelo, a partir da raiz deste repositorio:

```sh
python -m pip install -r requirements.txt httpx==0.28.1
python -m unittest discover -s tests -v
```

No repositorio separado da **Dialogy**, valide a integracao:

```sh
npx vitest run tests/audio-transcription-whisper.spec.ts tests/audio-transcription-jobs.spec.ts tests/audio-transcription-client.spec.ts tests/audio-transcription-route.spec.ts
```

Smoke com audio **real, falado e maior que 2 minutos**. Exporte `WHISPER_API_KEY`
no ambiente do terminal e execute (nao coloque a chave na linha de comando):

```sh
python scripts/smoke.py /caminho/audio.ogg --url https://whisper-api.klyraai.com.br
```

O script verifica versao/lotes/CPU, transcricao completa, health checks durante
processamento e reaproveitamento do resultado sem nova inferencia. Exibe somente
metricas. Teste adicional de recuperacao: envie um job, reinicie o container
durante processamento e confirme que o mesmo ID conclui apos a retomada.

Testes unitarios usam inferencia simulada; nao medem qualidade/velocidade do modelo.
Nem filas nem retries garantem ausencia absoluta de falhas: audio invalido, falta
de disco/memoria e indisponibilidade prolongada continuam tendo erros explicitos.
