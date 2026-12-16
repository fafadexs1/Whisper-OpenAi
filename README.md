# Whisper da Dialogy: faster-whisper 1.2.1

Servico independente, versionado neste repositorio. Usa `BatchedInferencePipeline`,
`batch_size=8`, CPU `int8`, modelo multilíngue `turbo`, 6 threads e um processo de
inferencia. A versao esta fixada em `requirements.txt`; nao usa `latest` ou `master`.
Referencia: [release 1.2.1](https://github.com/SYSTRAN/faster-whisper/releases/tag/v1.2.1)
e [API dessa versao](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py).

## O que muda

- `POST /v1/jobs` coloca o áudio e a fila SQLite em memória temporária e responde
  imediatamente com `202`. `GET /v1/jobs/{id}` consulta o andamento/resultado.
- A inferencia roda em um processo separado. Um audio longo nao bloqueia HTTP,
  health check ou novos uploads. A fila executa um audio por vez para limitar RAM.
- Conteudo, idioma, opcoes, modelo e escopo determinam o ID: pedidos repetidos
  recuperam o job existente. A Dialogy inclui workspace/mensagem no escopo.
- Falhas do processo de inferência permitem até 3 tentativas no mesmo contêiner. Um processo travado
  por mais de 2 horas e encerrado pelo supervisor; a tentativa e recuperada em
  um novo processo. Erros definitivos de audio/ausencia de fala sao informados.
- Áudios são removidos ao terminar. O Whisper guarda o resultado em RAM por
  60 segundos para a Dialogy buscá-lo. A limpeza roda a cada 5 segundos.
  O limite por upload é 100 MiB. A fila aceita até 100 jobs e 512 MiB de áudio
  pendente. O volume temporário de 1 GiB também recebe uploads em andamento.
  Reiniciar o contêiner descarta a fila e os resultados. O cliente precisa
  reenviar o áudio se o job expirou ou foi interrompido.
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
3. Preserve o volume do modelo `whisper-cache`. No primeiro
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

## Recuperação no EasyPanel

Na VPS da Dialogy, o Traefik acessa a porta 8123 pela rede Docker do EasyPanel.
A porta publicada no host fica em 127.0.0.1 para diagnóstico local ou via túnel SSH.
O projeto Compose é `dialogy_whisper` em `/etc/easypanel/projects/dialogy/whisper/code`.
Preserve o override do EasyPanel, o arquivo de ambiente e o volume do modelo.

Na produção, o EasyPanel reutiliza o cache de modelos da VPS.

```dotenv
WHISPER_CACHE_VOLUME=dialogy_whisper_whisper-cache
WHISPER_VOLUMES_EXTERNAL=true
WHISPER_MODEL_OFFLINE=1
WHISPER_MAX_QUEUE_BYTES=536870912
WHISPER_RESULT_TTL_SECONDS=60
```

O Compose exige o volume do modelo quando o modo externo está ativo.
O cache é montado em `/root/.cache`. O diretório `/data` usa tmpfs e o limite
de memória e swap é igual ao de RAM, desativando swap no contêiner.
Em instalações novas, deixe as opções acima sem definir até o primeiro
download. Para trocar o modelo, defina `WHISPER_MODEL_OFFLINE=0`, faça o deploy,
valide o novo cache e só então reative o modo offline.

Na VPS da Dialogy, o timer local verifica a cada cinco minutos se o contêiner desapareceu. Após 30 segundos
de ausência, o Compose recria o serviço e compila a imagem se necessário.
O timer respeita contêineres parados manualmente. Antes de remover o serviço
para manutenção, crie `/etc/dialogy-whisper.maintenance` e remova o arquivo ao
terminar. Consulte `journalctl -u dialogy-whisper-recover.service` para diagnóstico.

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
metricas. Para testar o reinício, registre o ID de um job de teste, reinicie o
contêiner e espere `/health` voltar a 200. O job anterior deve retornar 404.
Envie o áudio novamente e confirme que a nova transcrição conclui.

Testes unitarios usam inferencia simulada; nao medem qualidade/velocidade do modelo.
Nem filas nem retries garantem ausencia absoluta de falhas: audio invalido, falta
de disco/memoria e indisponibilidade prolongada continuam tendo erros explicitos.
