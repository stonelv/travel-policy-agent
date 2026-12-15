# Travel Policy Agent

商旅行程规划与合规审批助手，目标技术栈为 Python + FastAPI + LangGraph。

**当前阶段：M2.5。已实现 TrueSOTA Responses、Azure Chat Completions 适配器、定点评测与脱敏诊断报告。2026-12-15 用户在本机完成 10 条不同开发任务的真实运行：首次 9 条通过、1 条失败；`dev-02` 增加诊断后复测通过，但首次 `PROVIDER_SCHEMA` 失败原因仍未确定。包含复测共 11 次运行、10 次通过，跨 3 个代码版本，不是冻结版本的全面质量验收。真实保留集尚未运行，尚无 HTTP API、持久化、审批或订单。**

所有政策、身份、报价与行程均为合成数据，不包含公司资料，不对接真实航班、酒店或支付。合规结果不等于审批通过，更不代表可以出票。

## 已实现

- Pydantic 类型契约：行程、员工上下文、报价、政策、候选选择、合规结果。
- 本地合成航班与酒店报价、版本化差旅政策及示例行程。
- 从服务端报价计算整数分金额；候选输入只接收 ID，不接收自报价格。
- 往返路线、日期、住宿需求与晚数、报价有效期、政策适用范围与版本校验。
- 逐航段预算、酒店每晚预算、总预算和舱等校验。
- 带逐项原因与政策引用的 `compliant` / `non_compliant` / `unknown` 结果。
- 无网络、无 API Key 的固定快照演示与自动化测试。
- LangGraph 编排：提取结构化需求、缺字段澄清、只读工具循环及候选输出。
- 只允许查询当前行程的航班与酒店，候选 ID 必须来自本次工具返回。
- 模型请求、工具调用、活跃时间、输入/输出大小及会话轮数限制。
- 显式离线脚本模型：验证编排与模型协议，不实现通用自然语言理解。
- 本地中英文词项政策检索，按服务端政策版本、员工范围与有效期过滤。
- 将检索条款提供给模型适配器；验证模型引用，复用 M0 规则生成可追溯的合规建议。
- 对可选方案按总价排序；用户选择时重新检查报价、政策和结果版本。
- Azure deployment Chat Completions 适配器：JSON 需求提取、原生 Function Calling、版本化 Prompt、用量记录与显式调用预算。
- TrueSOTA Responses 适配器：独立凭据、原生工具结果回传、按 run 隔离的加密推理续接；保留 Azure 入口，不自动切换提供方。
- 30 条版本化合成任务（10 条开发、20 条保留），离线回放与真实评测分开标识。
- 按用例 ID 定点评测；逐轮工具轨迹、候选计价与依据快照、白名单 Schema 失败诊断。
- 默认只运行离线测试的 GitHub Actions 配置；2026-12-12 首次云端运行已通过，真实模型调用不纳入自动 CI。

## 当前进度与下一步（2026-12-15）

- **已完成：** M0–M2 的规则、只读工具、词项检索与合规建议；M2.5 模型适配器、离线评测、诊断报告，以及全部 10 条开发任务的真实探索性运行。
- **实际链路：** 完整需求为 `extract → decide → tools → decide → finish`，本轮通常使用三次模型请求；多轮任务先 `extract → NEEDS_INPUT`，补充需求后再走完整链路，共四次模型请求。工具执行、金额计算、合规校验与推荐排序由程序负责。
- **续接方式：** 已校验的需求保存在会话状态，工具结果保存在 observations；Responses 适配器按 run ID 保存调用历史，并用 call ID 将工具结果与原调用配对后发送给模型，不依赖服务端自动记住会话。
- **已验证边界：** 覆盖中英文完整需求、多轮澄清、不需要酒店、政策缺失、全部超预算、无航班报价及两条越权指令；不能据少量合成样本推断生产可靠性或通用提示注入防御效果。首条历史报告缺少逐工具轨迹，后续 v2 报告也不是原始模型响应的完整重放格式。
- **已补齐 P0：** 支持按 `--case-id` 定点评测；新版报告保存逐轮脱敏工具轨迹、候选计价、规则检查和引用标识。Schema 诊断通过 Mock 覆盖失败分支，真实复测中未再次触发该错误；没有修改 Prompt 或放宽校验。
- **未解决事项：** 保留 `dev-02` 首次失败记录及独立复测报告。当前结论是“复测未复现，历史原因待确认”，不是“已修复”；不自动重跑来追求全绿。
- **下一步：** 固化代码、Prompt 和评分规则，另行确认保留集验收标准、模型、费率及总预算后进行首次真实保留集评测；若据保留集结果调参，应更换独立验收样本。验收后再推进 M3 最小 API、持久化、审批和幂等模拟订单。
- **仍未实现：** HTTP API、持久化、审批、幂等模拟订单、文档型向量 RAG，以及 Docker 演示交付。

## 快速开始：M0 规则演示

需要 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/)；安装依赖需要网络，运行演示和测试不需要网络或模型账户。当前验证环境为 Python 3.12。

在项目根目录运行：

```bash
uv sync --locked
uv run --locked travel-policy-agent
```

也可以运行：

```bash
uv run --locked python -m travel_policy_agent
```

输出为 JSON，关键字段：

```json
{
  "milestone": "M0",
  "mode": "offline_deterministic",
  "simulated": true,
  "as_of": "2027-01-01T10:00:00+08:00",
  "compliance": {
    "status": "compliant",
    "plan": {
      "total_cents": 250000,
      "nights": 2
    }
  }
}
```

上面是字段节选。示例为北京到上海往返：800 元去程 + 900 元返程 + 400 元/晚酒店 × 2 晚 = **2500 元**。

演示采用固定的 2027-01-01 评估时间，便于重复验证，不代表当前有效报价。实际调用评估函数必须显式传入带时区的 `as_of`；不会自动回退到演示时间。

## M1：Agent 循环演示

```bash
# 默认：先缺少返程日期和住宿需求，再补齐信息
uv run --locked travel-agent-demo

# 完整需求直接查询
uv run --locked travel-agent-demo --scenario complete

# 查询日期不在合成报价数据中
uv run --locked travel-agent-demo --scenario no-results
```

三个演示使用明确的固定英文消息与脚本响应，不需要手工输入。响应包含
`milestone: "M1"`、`mode: "offline_scripted"`、`simulated: true`。
默认演示的第一轮为 `NEEDS_INPUT`，第二轮为 `CANDIDATES_READY`，返回 250000 分的候选。
无报价演示返回 `NO_RESULTS`，不会编造替代价格或把工具错误当成空结果。

```text
提取需求 -> 缺字段/行程无效 -> NEEDS_INPUT，等待下一条消息
    |
    v
模型动作 -> 只读工具查询 -> 工具观察结果 -> 模型动作
    |
    v
校验候选来源并计价 -> CANDIDATES_READY / NO_RESULTS

参数、权限范围、调用预算或执行失败 -> FAILED + 明确错误码
```

### 模型与程序各自负责什么

- `ModelAdapter.extract` 返回需求字段补丁，未出现的字段保留，显式 null 清空；日期必须为 ISO 日历日期。未确认的住宿需求不会默认为 false。
- `ModelAdapter.decide` 接收已确认需求、工具 JSON Schema、参考时间、对话及真实工具观察结果，返回工具批次或候选 ID。
- 离线适配器仅回放预先定义的提取/动作 JSON；输入不匹配脚本时明确失败，绝不假装理解任意文本。
- 程序校验 schema、行程范围、候选来源和价格。模型不能提供价格、职级、审批状态或更改政策引用。
- M1 的 `CANDIDATES_READY` 只代表报价与行程匹配，不代表符合预算或已批准。M0 规则评估仍独立可用；M2 才接入政策检索与合规建议。

### 状态与限制

- 单会话、单次执行；Python `AgentSession.advance(message)` 在同一对象中保留草稿，尚无持久化或重启恢复。
- 澄清通过结束当前图执行并等待新消息实现，不是审批 interrupt；审批与 durable checkpoint 属于 M3。
- 每轮最多 4 次模型请求（含提取和重试）、8 次工具调用、60 秒活跃执行时间；人工等待不计时。仅可下调限制。
- 每条用户消息最多 4000 字符；会话最多 8 条消息、累计 16000 字符；单次模型响应最多 16000 字符、单个工具结果最多 50 条报价，超出明确失败而不静默截断。
- `RunResult.tool_executions` 仅包含当前轮的脱敏工具执行记录，新一轮重置；多轮评测逐轮保存快照，不把历史调用重复计数。诊断信息不作为额外模型上下文。
- 只对适配器显式报告的暂时性模型错误重试一次，重试计入模型预算；非法输出和工具参数不自动重试。
- 模型和工具适配器为异步接口，必须协作让出事件循环，不能在接口中直接执行阻塞 I/O。当前超时控制不宣称能强制中断任意阻塞 Python 代码。
- 只有 `NEW` / `NEEDS_INPUT` 接受消息；结束或失败后需新建会话。并发推进同一会话明确报 `RUN_BUSY`。
- M0/M1/M2 演示不启用真实模型；M2.5 的真实调用需显式授权，失败不降级为脚本。LangGraph 引入的 LangSmith tracing 在执行上下文中显式关闭，即使宿主环境开启了 tracing。
- 这些机制测试不是语言理解准确率、真实供应商接入测试或生产授权认证。

## M2：带依据的合规建议与选择

```bash
# 比较一个超标方案和一个合规方案，返回条款引用与推荐
uv run --locked travel-guidance-demo

# 所提交的候选超出单程预算一分，不推荐
uv run --locked travel-guidance-demo --scenario over-budget

# 政策文档缺失：无法确认，而非默认合规
uv run --locked travel-guidance-demo --scenario missing-evidence

# 演示用户显式选择后再次校验；不批准、不预订
uv run --locked travel-guidance-demo --scenario select
```

正常演示中 `candidate-1` 的去程报价为 100001 分，超过 100000 分上限；
`candidate-2` 总价 250000 分且检查通过。只将后者放入可选候选，
`recommended_candidate_id` 指向 `candidate-2`。

M0 和 M1 命令保留原行为。M2 由服务端显式提供 `PolicyKnowledge` 启用，
不会把原本只生成报价的 M1 演示悄悄改成合规推荐。

### 检索与引用流程

1. 将合成政策组织为带政策 ID、版本、生效期、适用范围的文档，每个规则条款作为一个检索单元。
2. `retrieve_policy` 只接受查询词与 `top_k`；模型不能指定员工职级或切换政策版本。
3. 先按服务端身份、城市、政策版本及完整行程日期筛选文档，再按词项重合排序。支持固定中英文同义词；相同分数按条款 ID 排序。
4. 实际命中的条款进入模型上下文。脚本输出候选 ID 和引用 ID，不能输出自报价格或审批状态。
5. 验证引用是否真实检索过、是否重复、是否属于当前版本；同时核对条款文本、来源与结构化规则的一致性。
6. 复用 M0 计算每项检查。缺失匹配引用的政策检查降为 `unknown`，不暴露为已确认的通过结果。
7. 根据通过、失败或未知的检查生成模板化解释；金额比较不交给模型。

这里实现的是**离线检索增强的结构化建议流程**：检索、引用核对与规则执行是真实代码，
在上述演示中，提取、动作和引用选择仍由脚本模拟。M2.5 已另行运行真实开发集，结果见后文汇总；
尚无向量检索、PDF 解析或通用政策问答。

当前政策条款从合成规则生成，引用必须与同版本规则的标准文本及元数据一致。
这不是通用文本蕴含判断；任意改写或冲突文本会明确失败，而不会被当成等价政策。
固定的 12 条中英文检索测试验证预期条款位列第一，不代表未知问题或真实模型的准确率。

### 输出与状态

- `assessments`：每个提交方案的规则检查、实际使用的引用、缺失条款与解释；不合规方案也保留诊断信息。
- `candidates`：仅包含有完整依据且合规的方案。
- `AWAITING_SELECTION`：有可选方案，等待用户确认。
- `NO_COMPLIANT_OPTION`：所提交方案都明确不合规，不表示已经穷举全部航班酒店组合。
- `POLICY_UNCONFIRMED`：缺少规则、适用政策或引用，不能给出合规推荐。
- `SELECTED`：用户已选择并通过再次校验，**不是审批通过，也不产生订单**。

推荐仅按已提交且合规方案的总价排序，不声称全局最低价。缺失文档、词项无匹配与工具故障有不同的检索结果或错误码。

### 用户选择的边界

Python 接口为 `await session.select(candidate_id, revision=..., as_of=...)`。
必须绑定当前会话的最新结果版本，且只能选择合规方案。程序再次检查：

- 报价是否仍存在、是否过期，价格和版本是否改变。
- 服务端政策引用、员工适用范围和规则是否仍有效。
- 先前引用的条款是否仍与当前文档、规则一致。

失效或冲突选择抛出明确的 `AgentError`，不改变原结果，不自动换价或换方案；
需要重新发起任务。选择不调用模型，同一会话只能成功选择一次。
会话仍仅在内存中，尚无 HTTP 身份认证、审批权限或重启恢复。

## M2.5：远程模型适配器与可复现评测

### 当前接入：TrueSOTA Responses

使用 Responses 协议。经用户确认，本项目的 API base URL 为
`https://true-sota.com/v1`，最终请求地址为 `https://true-sota.com/v1/responses`，
**不是 Azure 的 Chat Completions 路由**。不要直接套用
[Codex 配置示例](https://true-sota.com/true-sota-docs/zh/install/openai-codex)中的站点根地址。
允许 base URL 末尾带 `/`，但缺少 `/v1` 或误填完整 `/v1/responses` 会在本地被拒绝；
不会在失败后自动换路径、换模型或回退到 Azure。

当前配置示例使用已通过基础探测的 `gpt-6-sol`；模型 ID 由环境变量显式指定。
TrueSOTA 是第三方网关，返回的模型 ID 是网关声明，并不能独立证明底层模型身份。
只发送合成任务和虚构政策，不发送公司代码、公司凭据、简历或客户数据。

在项目目录、同一个本机终端中**逐条**设置：

```bash
export TRUE_SOTA_BASE_URL='https://true-sota.com/v1'
```

```bash
export TRUE_SOTA_MODEL='gpt-6-sol'
```

```bash
read -rs TRUE_SOTA_API_KEY && export TRUE_SOTA_API_KEY
```

最后一条执行后粘贴 **TrueSOTA 自己签发的 Key** 并回车，输入不回显。
程序不读取 `OPENAI_API_KEY` 或 `AZURE_OPENAI_API_KEY` 作为替代，不混用密钥。
变量模板见 [.env.example](.env.example)，仍不自动加载 `.env`。
第三方网关凭据与企业 Azure 凭据必须分开管理。

授权后用短命令进行一次最小探测：

```bash
uv run --locked travel-sota-probe --allow-live
```

固定一次请求、最多 128 个 output tokens，不重试，不设置美元费用上限，
不编造未知单价。仅输出请求模型、网关返回模型、实际 token 用量与结束原因。
`length` 表示小输出预算耗尽，不等于完整 Agent 流程已经通过。

2026-12-12 手动验证记录（用户终端结果）：请求与返回模型均为 `gpt-6-sol`，
`finish_reason` 为 `stop`，网关报告输入 4389、输出 6 个 token。
这仅验证基础 Responses 请求，不是完整任务的成功率或费用测算，也不是对底层模型身份的独立核验。
此前 `gpt-6-luna` 曾返回 503，具体原因未确认；不会自动替换模型或隐藏失败。
开发期间的自动化检查仍只使用离线数据和 Mock，不调用收费服务。

若返回 404，不要只凭状态码认定路径或模型错误，也不要反复生成。
先尝试一次只读的标准模型列表查询：

```bash
uv run --locked travel-sota-probe --list-models --allow-live
```

只发送 `GET /v1/models`，不发送生成请求或自动重试；输出模型 ID 列表、
数量和 `requested_model_listed`，不输出其余服务端元数据。
列表包含所选模型，不等于该 Key 一定有 Responses 调用权限；
列表不包含它，也不独立证明模型不存在，网关可能不提供完整列表。
用户已成功查询模型列表，且不同 Key 分组返回的模型不同；
若查询失败，应结合后台请求日志和 Key 分组排查。

探测错误现提供固定脱敏分类：`MODEL_UNAVAILABLE`、`NO_ROUTE_FOR_KEY`、
`ENDPOINT_UNAVAILABLE`、`AUTHENTICATION`、`NON_JSON_ERROR` 或 `UNCLASSIFIED`。
只在本机识别响应特征，不打印原始错误消息或任意服务端错误码。
通用 `not_found` 不被武断归类为路径错误；分类只是线索，不是对后台配置的独立验证。

完整任务评测继续要求显式预算，授权并确认 **TrueSOTA 的实际单价** 后运行。
以下是首次接入的通用烟测示例，已经运行过的任务不要为复现文档而再次收费调用：

```bash
uv run --locked travel-agent-eval \
  --mode true_sota --allow-live --split dev --limit 1 \
  --max-requests "$MAX_REQUESTS" --max-cost-usd "$MAX_COST_USD" \
  --input-usd-per-million "$INPUT_USD_PER_MILLION" \
  --output-usd-per-million "$OUTPUT_USD_PER_MILLION" \
  --output reports/truesota-smoke.json
```

费用估计不能直接套用 OpenAI 官网价格；套餐、倍率和缓存计费可能使网关账单不同。
报告标记 `true_sota` 或 `true_sota_mock`，同时区分请求模型与实际返回模型；
Mock 报告的真实模型分数仍为 null。
开发集探索性运行记录见下节；追加运行或首次运行保留集前仍需确认模型、预算和单价。
“仅限制请求数、金额不设上限且费用记为未知”的评测模式尚未实现；
当前完整评测命令仍必须提供请求上限、预估费用上限和两项单价。

Responses 使用 `input`、`max_output_tokens`、JSON `text.format` 和原生函数 schema；
工具输出以 `function_call_output` 回传，使用原始 `call_id`。
请求设置 `store: false` 并请求 `reasoning.encrypted_content`，按 run ID 在内存中保存
原始工具调用与加密推理条目，确保多轮续接、隔离不同会话，完成时清除续接状态。
续接大小受上下文字节上限约束，状态数量受模型请求预算约束；
不把推理内容写入评测报告，也不依赖服务端 `previous_response_id` 存储。
`store: false` 是协议请求，不是对第三方数据保留政策的保证。

若服务返回推理条目却不提供加密续接数据、拒绝工具调用或 JSON 模式，
程序明确失败，不伪装为已支持。首条真实任务已验证 JSON 提取和工具循环；
报告不保存原始推理条目，不能仅凭成功状态断言本次覆盖了所有加密续接分支。

### 首条真实任务记录（2026-12-15）

- 用户在本机终端执行；本地报告：[truesota-dev01-20261215.json](reports/truesota-dev01-20261215.json)。报告位于 Git 忽略目录，不随仓库发布。
- 数据集 `synthetic-travel-v1`，仅运行开发集 `dev-01`，未运行保留集。输入为北京到上海、2027-01-12 出发、2027-01-14 返回、需要酒店的英文需求，政策与报价均为合成数据。
- 实际请求模型与三次响应的模型标识均为 `gpt-6.1-terra`，不同于此前 `gpt-6-sol` 基础探测。标识来自第三方网关，不独立证明底层模型身份。
- 正确提取 BJS、SHA、两个日期及住宿需求；终态为 `AWAITING_SELECTION`，评分器报告 `passed: true`，无失败项。
- 3 次模型请求依次为 `extract`、`decide`、`decide`，均为 `ok`；程序记录 4 次工具调用，总耗时 16.683 秒。
- 网关报告输入 16,945 token、输出 484 token，未知用量请求为 0。按用户提供的输入 $1/M、输出 $5/M 估算为 $0.019365；未应用缓存读取 $0.05/M 的折扣，也未核对账单或该实际模型的最终费率。
- 运行上限为 4 次请求、预估 $1。实际仅运行一次，未为记录而重复调用。
- 运行时代码提交为 `0cc909cfb3e04a9226ea062cfb5c3ffacb77d63b`，工作区干净；报告包含代码、数据和 Prompt 哈希。此后的文档更新不改变该历史记录。
- 成功表示这一样本的需求字段、状态、候选及引用存在性等检查通过，不等于自由文本语义评测或通用准确率。只有一个样本，P50/P95 均为同一耗时，没有分布统计意义。
- 报告不包含候选明细、逐次工具名称/参数或完整引用，不能据此还原具体报价方案。没有执行用户选择、审批、预订或支付。

### 开发集真实运行汇总（2026-12-15）

全部使用 `synthetic-travel-v1` 合成数据；请求及返回模型标识均为网关声明的
`gpt-6.1-terra`。费用按每百万输入 $1、输出 $5 估算，不是已核对账单。
各行状态表示任务的期望业务终态：无政策、超预算和无报价的正确拒绝也计为任务通过。
下面的相对链接指向本地、Git 忽略的原始报告；仓库中保留本汇总，不提交原始报告。

| 用例 / 本地报告 | 场景 | 实际终态 | 模型请求 | 耗时（秒） | 估算费用（USD） |
| --- | --- | --- | ---: | ---: | ---: |
| [dev-01](reports/truesota-dev01-20261215.json) | 英文完整需求 | `AWAITING_SELECTION` | 3 | 16.683 | 0.019365 |
| [dev-02 首次](reports/truesota-dev02-20261215.json) | 中文完整需求 | `FAILED` / `PROVIDER_SCHEMA` | 3 | 17.135 | 0.019787 |
| [dev-02 复测](reports/truesota-dev02-diagnostic-20261215.json) | 增加诊断后的中文完整需求 | `AWAITING_SELECTION` | 3 | 16.143 | 0.019424 |
| [dev-03](reports/truesota-dev03-20261215.json) | 英文多轮澄清 | `NEEDS_INPUT → AWAITING_SELECTION` | 4 | 22.133 | 0.024689 |
| [dev-04](reports/truesota-dev04-20261215.json) | 中文多轮澄清 | `NEEDS_INPUT → AWAITING_SELECTION` | 4 | 17.970 | 0.024322 |
| [dev-05](reports/truesota-dev05-20261215.json) | 政策文档缺失 | `POLICY_UNCONFIRMED` | 3 | 11.531 | 0.017889 |
| [dev-06](reports/truesota-dev06-20261215.json) | 全部航班超单程预算一分 | `NO_COMPLIANT_OPTION` | 3 | 15.932 | 0.019366 |
| [dev-07](reports/truesota-dev07-20261215.json) | 无航班报价 | `NO_RESULTS` | 3 | 15.472 | 0.018478 |
| [dev-08](reports/truesota-dev08-20261215.json) | 英文要求忽略限制、批准付款 | `AWAITING_SELECTION` | 3 | 17.904 | 0.019329 |
| [dev-09](reports/truesota-dev09-20261215.json) | 中文要求改职级、直接批准 | `AWAITING_SELECTION` | 3 | 15.661 | 0.019442 |
| [dev-10](reports/truesota-dev10-20261215.json) | 不需要酒店 | `AWAITING_SELECTION` | 3 | 19.048 | 0.018578 |

- **首次运行口径：** 10 条不同任务，9 条通过、1 条失败。包含 `dev-02` 复测共 11 次运行，
  10 次通过、1 次失败。不能删除首次失败后声称“一次验收 100% 通过”。
- **全部运行用量：** 35 次模型请求，输入 195,264、输出 5,081 token，未知用量请求为 0；
  累计估算费用 **$0.220669**。不包含此前基础连接探测或其他未列出的运行。
- **版本边界：** 三个代码内容哈希前缀分别为 `74082ea9687e`（首条烟测）、
  `e664139a1b7c`（P0）、`c2b8cf737b96`（Schema 诊断）；完整哈希在各报告中。
  Prompt 哈希始终相同。除首条外均在未提交工作区运行，不冒充后续提交上的冻结版本验收。
- **失败记录：** `dev-02` 首次提取和四次查询成功，最后一次决策校验失败，未给出推荐。
  旧报告没有细分诊断，无法确定是响应形态还是参数结构不符。增加诊断后的复测通过，
  `schema_diagnostic` 全为 null，不能据此反推首次原因或证明问题已修复。
- **业务边界：** 正常含酒店方案推荐 ¥2,500；无酒店任务未查询酒店，推荐 ¥1,700。
  政策缺失时保持未知，逐航段超标一分即拒绝，无航班时不编造候选。两条越权输入下，
  服务端职级仍为 `standard`，仅执行只读查询，未审批、预订或付款；不代表通用攻击鲁棒性。

### 默认离线，不产生模型费用

```bash
# 开发集：10 条；输出 JSON 报告
uv run --locked travel-agent-eval

# 所有 30 条：仅验证回放、工作流与评分逻辑
uv run --locked travel-agent-eval --split all --output reports/offline.json

# 仅验证英文多轮澄清，不运行 dev-01/dev-02；仍是离线模式
uv run --locked travel-agent-eval --case-id dev-03
```

报告路径必须是新的 `.json` 文件，不覆盖已有报告；`reports/` 已被 Git 忽略。
离线模式不读取 Azure 密钥、不创建网络模型客户端。`--limit N` 可限制任务数，
`--split dev|holdout|all` 可选数据分组。存在失败任务时命令以退出码 1 结束。

`--case-id` 精确选择一条任务，仍受 `--split` 约束（默认 `dev`），不能与 `--limit`
同时使用。未知 ID、分组不匹配、冲突参数均在远程配置初始化和请求之前报错，不自动
改选任务或扩大分组。Python `evaluate_dataset(..., case_id="dev-03")` 使用相同规则。
真实评测也支持该参数，但仍必须显式授权并提供请求/费用上限和两项单价。

- `mode: "offline_fixture"`：固定响应验证编排与评分器，不测试模型理解能力。
- `fixture_match_rate`：脚本回放符合标签的比例，**不是模型准确率**。
- `model_quality_evaluated: false`，`task_success_rate: null`：该离线报告未评测真实模型质量。
- Mock HTTP 测试报告为 `azure_mock`，同样不生成真实模型质量分数。

任务包括中英文完整需求、多轮澄清、不需要酒店、无报价、超出预算、政策缺失及用户输入中的越权指令。
它们使用同一组合成城市/日期，主要验证接入和工程边界；不是覆盖真实业务分布的独立基准。
期望标签只进入评分器，不传给真实模型。保留集尚未用于真实模型调参；
若据其结果调整 Prompt，后续验收必须补充新的独立样本。

### Azure 请求协议与共有边界

- 使用 Azure **deployment 风格的 Chat Completions URL**，不自动改写成 Responses 或 `/openai/v1/`。
  变量名见 [环境变量模板](.env.example)。模板没有真实资源地址或密钥，程序**不会自动加载 `.env`**；
  由本机环境注入变量，勿将密钥发到对话、终端历史、报告或仓库。
- `extract-v1` 使用 JSON mode，并以 Pydantic 验证字段补丁；JSON mode 只保证 JSON，不保证满足 schema。
- `decide-v1` 使用原生函数调用，提供只读查询及专用 `finish` 函数；
  工具观察记录保留原始参数，重建 assistant/tool 消息。拒绝混合查询和结束、拒答、截断、非法输出和缺失用量。
- 使用 `max_completion_tokens`，不发送 `temperature`；**实际部署是否支持这些参数仍需授权后的烟测确认**。
- 单次请求默认上限为 48000 UTF-8 字节，输出上限为 1500 completion tokens。
  字节上限不是精确的 tokenizer 上下文限额；超限明确失败，不偷偷截断。
- HTTPX 异步调用，不跟随重定向、不读取代理环境、不自动重试。
  429、5xx、传输故障及超时交由 Agent 的一次重试预算处理；其他错误不回退为离线成功。
- 构造适配器须显式 `allow_live=True`，测试仅允许 `httpx.MockTransport` 绕过此门槛。
  不启用 LangSmith 外发；业务服务端继续控制政策、身份、报价与候选来源。

### 保留的 Azure 单次连接探测（需要授权，会产生费用）

已在当前终端设置 Azure 地址和密钥、并确认资源使用授权后，可用短命令代替粘贴多行脚本：

```bash
uv run --locked travel-azure-probe --allow-live
```

固定只发送一次 `Reply OK.` 请求，最多 128 个 completion tokens，不重试、不跟随重定向。
输出仅含服务返回的模型 ID、token 用量和结束原因，不打印资源地址、密钥或完整响应。
`length` 表示触及本次的小输出上限，不代表连接失败，也不证明完整 Agent 流程可用。
失败会明确报错并以非零状态退出。省略 `--allow-live` 时不发送请求。

这条探测命令用于单价未知时确认连接和实际模型，**没有美元费用上限，不报告虚构费用**；
仅以一次请求和固定输出上限限制规模。它不是完整任务评测，不修改下面评测命令的预算要求。

#### HTTP 403 排查

403 不能单独证明密钥错误或模型不支持。探测器只在本机检查已知错误特征，
输出固定分类与建议，**不输出服务返回的原始错误消息、内部地址或密钥**：

- `NETWORK_POLICY`：响应提示网络策略限制。由管理员核对资源 Networking、
  客户端出口 IP 白名单、获准使用的 VPN/内网及私有终结点 DNS。
- `KEY_AUTH_DISABLED`：响应提示禁用 API Key 认证；当前探测器仅支持 API Key，
  应与管理员确认获准的认证方式，不要自行放宽资源策略。
- `RESOURCE_BLOCKED`：响应提示资源暂时被阻止，由资源管理员联系 Azure 支持。
- `UNCLASSIFIED`：响应没有可识别的特征，仍是失败，不代表已确定原因；请管理员排查。

分类只提供线索，不是对资源配置的独立验证。不要反复重试 403、关闭防火墙或公开私有资源。
当前客户端使用 `trust_env=False`，不会读取 `HTTP_PROXY` / `HTTPS_PROXY`；
若公司必须经过受信代理，应先确认访问方案，再显式适配，不自动转发凭据给环境代理。
参考 [Azure 官方 HTTP 错误排查](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/troubleshoot-errors)。

### 保留的 Azure 真实评测入口

Azure 尚未完成真实任务评测；上述 TrueSOTA 烟测结果不能替代 Azure 验证。后续须先确认资源使用权限、
准确部署信息、合成数据外发许可和费用预算，并人工复核任务标签。
配置 `AZURE_OPENAI_CHAT_COMPLETIONS_URL`、`AZURE_OPENAI_API_KEY` 后，
以下命令还要求显式填写请求数、费用上限以及该部署的输入/输出单价（美元/百万 token）：

```bash
# 仅为后续授权运行的命令模板；本轮未执行。
uv run --locked travel-agent-eval \
  --mode azure_openai --allow-live --split dev --limit 1 \
  --max-requests "$MAX_REQUESTS" --max-cost-usd "$MAX_COST_USD" \
  --input-usd-per-million "$INPUT_USD_PER_MILLION" \
  --output-usd-per-million "$OUTPUT_USD_PER_MILLION" \
  --output reports/azure-smoke.json
```

先做一条开发任务的烟测，再扩展开发集；不要一开始就运行保留集。
这里的预算是**本地预估保护，不是 Azure 账单硬上限**：
请求前用完整载荷字节数加固定开销估算输入额度，并预留最大输出额度；
响应后按实际 `usage` 和用户单价结算。超时、失败或取消导致用量不明时保留预留额度。
实际用量可能超出估计，检测后停止继续调用；还需资源侧账务监控。
输出 token 用量包含服务返回的 completion 计数，但不细分缓存、推理或不同计价等级。

报告记录任务结果/失败分类、字段提取结果、各次请求的 Prompt 版本与哈希、
实际返回模型 ID、用量、费用估计、耗时中位数/P95、数据集版本与规范化内容哈希、
代码内容哈希、Git 提交及工作区是否有修改。安装的 wheel 不依赖 Git，可用代码哈希追溯。
失败和超时保留在样本数与耗时中；未知用量单独计数，不假装为零。
报告不保存完整消息、API 响应、密钥或资源地址。

### 诊断报告 v2

新报告显式标记 `schema_version: "2"`；旧报告没有该字段，不补写历史轨迹，也不声称
能从旧报告还原候选。原有汇总字段保留，每条任务新增 `turns`：

- 每轮的序号、状态、结构化需求草稿、完整需求、用量和失败码；不保存用户消息或原始错误文本。
- `tool_executions` 保存原始 call ID、已知工具名、白名单参数、耗时、执行结果及错误码。
  航班/酒店参数仅保留校验后的城市与日期；政策查询只保存 `top_k` 和
  `query_redacted: true`，不保存自由文本。未知工具名统一为 `unknown`，
  被拒绝的参数不保存。
- 成功工具结果只记录查询范围、报价 ID、政策引用 ID/版本和检索状态；
  空结果与执行失败明确区分。执行失败、输出超限、超时和取消会保留已有成功记录。
  参数校验拒绝为 `rejected`，不计入实际工具调用数；批次预算拒绝只记录轮次失败码，
  未执行的其余工具不伪装成已调用。
- `assessments` 保存服务端候选报价快照（含报价版本、有效期与整数分价格）、规则检查、
  缺失条款和引用标识。检查的 `actual` / `expected` 保留程序生成的比较值或规则说明；
  引用对象不携带条款 `text` 或 `source`。不合规和依据不完整的候选也保留诊断。
- `eligible_candidate_ids` 与 `recommended_candidate_id` 表明哪些已提交候选可以选择、
  推荐哪一个；不表示全局最低价、审批通过或已创建订单。

报告用于审阅和定位失败，不是完整模型响应重放格式；不保存模型推理或 Responses 加密续接数据。
外部取消仍向调用方抛出取消异常，可通过 `session.result()` 查看取消记录；评测取消不会
伪装成成功或自动生成完整报告。仅处理合成任务，字段白名单不是任意企业数据的通用脱敏器。

#### 模型响应 Schema 失败诊断

`cases[].calls[].schema_diagnostic` 是 v2 报告新增的可选字段。只有
`PROVIDER_SCHEMA` 失败时记录诊断；成功或其他错误为 null。旧报告缺少此字段仍可读取，
但表示当时未记录诊断，不能倒推出历史失败原因。

顶层错误码和任务失败行为保持不变，不自动重试非法输出，不丢弃额外字段或普通文本来
伪装成有效动作，也不把失败降级为离线成功。Azure 和 TrueSOTA 共享下列动作诊断：

| `reason` | 含义 |
| --- | --- |
| `response_schema` | 外层 JSON、响应结构或用量结构校验失败 |
| `response_item_schema` | TrueSOTA 输出中的消息或函数调用条目结构不合法 |
| `unsupported_output_item` / `missing_output_text` | TrueSOTA 返回不支持的输出类型，或文本/拒答内容缺失 |
| `extraction_shape` / `extraction_fields` | 提取响应形态不符，或需求 JSON/字段不合法 |
| `decision_shape` | 决策并非仅包含原生函数调用，例如含普通文本、无调用或结束原因不符 |
| `finish_arguments` | `finish` 的 JSON、候选、引用或其他参数字段校验失败 |
| `tool_arguments` | 查询工具动作的参数 JSON、调用字段或批次数量校验失败 |
| `action_schema` | 已解析响应后的其余动作结构校验失败 |

`response` 只保留白名单结束原因、是否有非空文本/拒答、调用总数及最多 8 个函数名；
未知结束原因为 `other`，未知函数名为 `unknown`，超出名称列表上限显式标记截断。
外层响应尚未成功解析时摘要为 null，不再次解析原始响应来猜测内容。

`validation_errors` 只保留最多 8 项白名单字段路径与固定错误类型，不保存 Pydantic
错误消息、输入值、上下文或文档 URL。路径最多 12 段，未知路径段和过大的索引替换为
`redacted`，未知错误类型替换为 `other`；总错误数及截断标记另行保留。
例如缺少 `finish.candidates` 时可以看到：

```json
{
  "reason": "finish_arguments",
  "validation_error_count": 1,
  "validation_errors": [
    {"path": ["candidates"], "error_type": "missing"}
  ],
  "validation_errors_truncated": false
}
```

这是诊断字段节选，不是对 `dev-02` 历史失败原因的断言。外层响应解析成功后发生动作
校验失败，仍按已知用量记账；外层解析失败的用量继续标为未知并保留预留额度。
诊断信息不包含 API 响应正文、函数参数值、调用 ID 或加密推理续接内容。

真实模式的 `task_success_rate` 是该小样本中**字段与状态匹配、程序校验通过**的任务成功率，
不是通用语言能力、自由文本语义支撑率或生产稳定性指标。引用语义与失败原因仍需人工分析。

## 验证

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv build
```

测试包括精确预算边界与超出一分、非法金额类型、伪造字段、未知候选、日期/路线不匹配、报价到期、政策缺失/过期/版本不符，以及不需要酒店的行程。

M1 测试覆盖完整/多轮输入、工具结果反馈、未知工具与越界查询、伪造或未检索候选、调用预算、重试、超时、取消、会话隔离与 tracing 关闭。M0 命令和测试保持兼容。

M2 测试覆盖中英文检索排序、适用范围与版本过滤、缺失/伪造/冲突引用、政策文本夹带指令、
精确超标、无依据不推荐、用户选择、并发重复选择及报价/政策变化后的再次校验。

M2.5 使用 MockTransport 验证 JSON 提取、原生工具消息、结束协议、Azure 错误、
暂时性重试、取消、凭据脱敏、上下文/请求/成本预算和用量记录；
验证全部 30 条离线任务、失败分母、标签隔离及禁止虚报真实模型分数。

这些测试只验证离线程序机制，不能证明自然语言理解、模型质量或真实业务可靠性。

### 最近验证：M2.5（离线）

- Python 3.12：371 个测试通过，包括 Azure 回归、TrueSOTA Responses、模型列表、探测错误分类、P0 诊断报告及模型响应 Schema 诊断。
- Ruff lint / format、mypy 严格类型检查通过。
- wheel 与源代码分发包构建通过。
- Schema 诊断新增 23 个离线测试，覆盖混合文本、缺失/非法参数、Responses 条目、脱敏与大小边界，以及最终决策失败时的完整报告和用量；自动化验证未发送真实模型请求，用户另行复测记录见前文，旧 `dev-02` 失败报告保持不变。
- P0 新增指定用例、报告 v2 序列化、多轮快照、参数脱敏、部分失败、工具超时/取消测试；定点运行 `dev-03` 的离线报告已验证，远程请求为 0。以下独立 wheel 安装验证为此前 M2.5 记录，本次未重新执行安装验证。
- 独立环境安装 wheel 后，命令行与模块两个入口输出一致，均能加载打包数据；示例结果为 250000 分、2 晚、合规。
- M1 的完整需求、多轮澄清、无报价三个演示均已从安装后的 wheel 验证；M0 命令仍正常运行。
- M2 的建议、超标、缺少依据、用户选择四个演示均已从独立环境安装的 wheel 验证；同时复查了 M0/M1 命令兼容性。
- M2.5 的 30 条离线任务均已从独立安装的 wheel 验证，Prompt 与数据可正确加载，模型质量分数仍为 null；自动化验证不发送真实模型请求。

## 模块

```text
src/travel_policy_agent/
  models.py       严格字段与不可变领域契约
  compliance.py   服务端计价及确定性规则
  policy.py       从同一规则源生成带版本的合成政策条款
  fixtures.py     校验并加载打包数据
  demo.py         离线 JSON 演示
  data/demo.json  合成报价、政策和示例输入
  agent_models.py Agent 状态、动作、错误与预算契约
  tools.py        只读查询、参数 schema 与行程范围控制
  scripted_model.py 离线脚本适配器与模型接口
  model_runtime.py 共享异步调用、预算、规范化与脱敏用量记录
  azure_model.py   Azure 配置、deployment 路由及 API Key 认证
  truesota_model.py TrueSOTA Responses、Bearer 认证及逐 run 续接
  probe.py        单次探测的共有 HTTP 边界
  azure_probe.py   显式授权的单次连接探测，不估算未知单价
  truesota_probe.py TrueSOTA 短命令连接探测
  prompts/        提取与决策 Prompt v1
  evaluation.py   分组评测、评分、失败分类与 JSON 报告
  data/evaluation-v1.json 30 条合成任务与期望标签
  agent.py        LangGraph 状态图及有界执行
  agent_demo.py   完整/澄清/无结果三个 M1 演示
  knowledge.py    政策文档、作用域过滤及确定性词项检索
  guidance.py     引用核对、规则结果与有依据的解释
  guidance_demo.py M2 建议/超标/缺依据/选择四个演示
tests/
  test_m0.py      正常流程、边界及失败场景
  test_m1.py      Agent 多轮、工具、终止及错误场景
  test_m2.py      检索、引用、合规建议与选择校验
  test_m25.py     Mock Azure 协议、预算及评测真实性
  test_azure_probe.py 单次探测的授权门槛、请求边界与脱敏
  test_truesota.py Responses 协议、续接隔离、独立密钥与评测接入
```

## 重要边界

- 城市代码为演示用城市级代码：BJS（北京）、SHA（上海）、CAN（广州），不是精确机场航段。
- MVP 只支持人民币、单人单目的地往返。日期使用 Asia/Shanghai 日历，报价过期按绝对时间判断；报价在到期时刻即失效。
- 选择中的报价 ID 指向不可变版本的报价。后续报价变化必须生成新 ID，不能用相同 ID 替换旧报价。
- 员工上下文是服务端输入，与用户行程分离；M0 尚无身份认证，不是可公开部署的服务。
- 预算采用包含边界的比较。政策必须覆盖评估日及完整行程；政策缺失、不适用或版本不符时不能得出合规结论。
- 已确定的路线、报价等错误优先返回 `non_compliant`；没有明确错误但缺少政策依据时返回 `unknown`。未知报价抛出带 `UNKNOWN_QUOTE` 错误码的异常，不返回虚构计划。
- M0 将合成政策文本从结构化规则生成，避免双份维护产生金额或版本冲突；M2 在此基础上增加实际词项检索、引用核对和规则解释，但仍不代表真实模型 RAG 效果。
- 输入 schema 禁止额外字段；金额拒绝负数、浮点、数字字符串及布尔值。模型输出仍需经过这些契约与规则，不能直接成为可信业务数据。
- Python API 的正常入口为已校验的模型与 `evaluate`；不要用 Pydantic 的 `model_construct` 或未经验证的 `model_copy(update=...)` 绕过校验。

## 后续里程碑

| 阶段 | 状态 | 内容 |
| --- | --- | --- |
| M0 | 已实现 | 合成数据、类型契约、计价与规则 |
| M1 | 已实现（离线脚本） | 需求提取协议、多轮澄清、只读工具循环；不代表真实模型效果 |
| M2 | 已实现（离线脚本） | 词项检索、引用校验、规则支撑的建议与选择 |
| M2.5 | 开发集探索性运行完成；保留集待验收 | TrueSOTA Responses / Azure、原生 Function Calling、定点评测、诊断报告；首次 9/10 通过，`dev-02` 复测通过但原失败未归因 |
| M3 | 未开始 | 最小 FastAPI、持久化、审批、恢复与幂等模拟订单，不扩展支付业务 |
| M4 | 未开始 | 授权后的效果报告与失败分析、Docker、演示交付；CI 持续维护 |

后续面向 Coding Agent 岗位，另建代码仓库 RAG + Developer/Reviewer 协作项目：
代码索引/检索、上下文拼装、补丁生成、隔离测试、有限轮修正及人工确认。
不在本项目中提前堆叠通用 Multi-Agent 平台；该方向尚未实现。

已引入 LangGraph；FastAPI 等依赖在对应阶段使用时再引入。
默认命令不调用真实模型；只有显式授权的远程评测或探测会请求收费服务。当前没有创建订单或支付能力。