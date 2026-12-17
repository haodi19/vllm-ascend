# MoE 原生 C++ 权重更新（实验扩展）

有效性能结果统一见 [MoE 卸载实验总记录](moe_experiment_results_zh.md#native-20261124)；本页不再记录独立实验。

<a id="moe-原生-c-权重更新实验扩展"></a>
<a id="实现范围"></a>

## 实现与兼容范围

### 加载流完成查询对照

`native_completion_mode` 默认 `stream_sync`，保留原 `aclrtSynchronizeStreamWithTimeout`。
选择 `stream_query` 时，仅将 native decode 图中权重提交后的完成等待替换为 C++
`aclrtStreamQuery` 查询循环；继续使用原加载流、相同拷贝、缓存策略及完成门控。
仅在状态为 COMPLETE 时返回；NOT_READY 时让出 CPU 后继续查询，超时仍为 30 秒，
API 错误或未知状态直接失败，不提前发布完成，也不自动退回原 API 掩盖失败。
并行组的两个加载流使用相同完成方式，eager/prefill 路径保持原样。

这是针对搬运后同步长尾的待验证优化，不预设驱动唤醒就是根因。
采集阶段新增 `completion_evidence`，记录完成等待的 Host 墙钟、线程 CPU 时间与查询次数；
墙钟减 CPU 时间包含阻塞与失去调度的时间，不能单独当作驱动唤醒时间。
这些时钟采样和 MSTX 标记在正式计时阶段关闭。

在容器内、项目目录下执行以下命令，后台依次测试 token128 的四组 cap1 配置：
原串行 `baseline`、查询完成串行 `query1`、原并行 `parallel1`、查询完成并行 `parallel_query1`。
每组同一服务内 5 次预热、20 次正式计时、随后采 profile；启动前先执行小张量严格完成、
权重/scale/映射一致性和无 GIL 依赖检查。检查失败不无限重试。

```bash
python -u -B script/run_native_parallel_retry.py --npu 3 --completion-query
```

沿用原后台恢复机制：启动/运行失败只重试本组，结束本次进程后清 page cache，成功组保留。
结果自动使用 `bench_results/native_completion_retry_01`、`_02` 等空闲目录。
命令直接打印实时日志查看命令；四组数据、同工作量分层比较，以及同步区间的设备占用、
尾部空闲和线程 CPU 耗时统一进入根目录 `summary.txt`。
需要指定 NUMA node1 时，在上述命令前加 `numactl --membind=1`。

只测某一组可继续使用 `run_native_overlap_suite.py --variant query1` 或 `parallel_query1`；
对应 cap2 组为 `query2`、`parallel_query2`。未指定新组或完成方式的原命令保持原路径。
验收以无 profiler/MSTX 的 Decode、TPOT 及输出一致性为主，同时核对同加载数的同步尾部、
Host 间隔、加载流空泡和线程 CPU 成本，不能仅凭 profile 中某个分项缩短认定整体优化成功。

### native 预取与按需并行扩展

`native_parallel_demand=true` 仅扩展原 `native` 的 FATE decode 图，默认关闭。
路由结果就绪后，计算流直接发布按需请求，不先等待预取完成。
预取和按需各使用一个常驻 C++ 工作线程及独立加载流；不在每次请求时创建线程。
eager、prefill、预测方法及原 native 默认执行路径保持不变。

预取先完成规划并保留在途目标槽位，再释放缓存策略锁进行搬运。
按需使用这份规划识别已驻留、预取在途及真正缺失的专家：复用在途专家，
其余缺失专家在另一条流加载。槽位不足时，按需等待预取完成后才回收未使用的槽位。
按需独立搬运和预取依赖均完成后，才发布最终映射、放行设备消费；
预取的临时映射不会单独写回设备。两侧使用独立的专家 ID/分数缓冲。

对照组 `baseline/parallel1` 使用相同预取上限 1，`prefetch2/parallel2` 使用相同上限 2。
每组仍为同服务内 5 次预热、20 次无 profiler/MSTX 正式计时，随后独立采集 profile。
测试入口先运行小张量双工作线程、双加载流组图的严格完成和权重/scale/映射检查，失败则停止。
本地 CPU 回归不能代替 NPU 检查；本扩展尚无实机性能结论。

```bash
source /data/libvirt/images/l00992607/moeoffload/env.sh
cd /data/libvirt/images/l00992607/moeoffload/vllm-ascend
git pull --ff-only origin dev/moeoffload-worker-poll
nohup numactl --membind=1 python -u -B script/run_native_overlap_suite.py \
  --npu 6 --tokens 5 128 --variant baseline parallel1 prefetch2 parallel2 \
  --output-root ./bench_results/native_parallel_01 \
  > native_parallel_01.log 2>&1 < /dev/null &
tail -f native_parallel_01.log
```

只跑 token5 时使用 `--tokens 5`；单独补跑某组时使用 `--variant parallel2` 等。
未运行的组可继续写入相同根目录；完整成功组会跳过，新一轮独立实验改用 `_02`。
最终返回根目录的 `summary.txt`，各组 profile 仍在对应 `token*/组/profile/native/`。

批量入口默认对服务启动超时自动恢复：权重加载完成后，连续 120 秒没有新服务日志
即判定启动停滞并清理该组；权重加载本身不计入这 120 秒。
持续输出日志的启动过程仍保留 1800 秒总时限。当前组最多尝试 3 次，
重试间隔 30 秒。每次必须确认上一服务进程组退出且两个端口均已释放，才重启该组。
失败记录移到根目录 `retry_history/token*/组/attempt_01/` 等，成功组不重跑、不删除。
同一根目录重新执行时可跳过已成功组，并继续有明确超时及清理记录的失败组；
运行中的旧脚本不会自动加载更新，需要等它退出后重新执行命令。
编译、输出一致性、profile 校验等其他失败保留现场，不自动重试；
无法确认旧服务清理完成时停止批次，避免叠加启动模型。重试次数跨恢复执行累计。

并行 profile 记录两条实际加载流，分别统计全窗口空泡及两流占用区间并集的空泡
（10≤间隔<5000μs，不额外做 IQR）；后者不表示整卡空闲。
Host 按同层/下一层访问次序配对，保留负间隔及实际重叠时长，不再删除重叠样本。
另记录在途期间按需规划、独立搬运完成、槽位不足退回等待、复用在途专家的次数。
原两种串行 Host 间隔重统计在对照组保留，在并行组明确标为不适用；
并行组计算早/晚分类暂不可用，不伪造边界或补零。

### native 预取覆盖与输入量化重叠对照

新增 `script/run_native_overlap_suite.py`，在原 native 上分别验证两项变化：
预取缺失专家上限从 1 增至 2；W4A8 decode 图中把输入动态量化放到按需 publish
之后、严格 wait 之前，与权重 H2D 并行。保留单个 C++ Host 工作线程，
不启用 native_pipeline，不提前提交缓存映射。输入分组仍在权重就绪后执行；
本实现没有把整个输入整理流程前移。原始浮点输入仍用于下一层专家预测。

四组为 baseline、prefetch2、input_overlap、combined；默认依次测试 token5 和
token128，每组 5 次预热、20 次正式请求，再在同一服务采 profile。正式计时不启用
MSTX/profiler。沿用原来的 Host 间隔、加载流空泡及两种重统计流程；
原分析不能可靠分类的样本仍标为不可用或估算。

```bash
nohup python -u -B script/run_native_overlap_suite.py --npu 6 \
  --output-root ./bench_results/native_overlap_opt_01 \
  > native_overlap_opt_01.log 2>&1 < /dev/null &
tail -f native_overlap_opt_01.log
```

只跑 token5：追加 `--tokens 5`。只跑某一组：追加 `--variant input_overlap` 等。
不同未运行组或另一种长度可用同一个根目录追加；完整成功组跳过，启动超时按上述规则恢复。
需要 NUMA node1 时，在 Python 命令前加 `numactl --membind=1`。
结果布局为 `token5/baseline/native/`、`token5/baseline/profile/native/` 等，
各组和两种输出长度的所有摘要统一写入根目录 `summary.txt`。

输入重叠默认关闭，通过 `expert_offload_config.native_overlap_input_quant=true`
启用，仅允许 native。运行前自动执行小张量量化一致性测试，覆盖 eager、图重放、
FP16/BF16、1/2/3 行和零输入；不一致即停止该组。随后还检查模型图的启用标记，
避免不支持的量化路径被误当成已优化。四组生成内容及用量不一致时，总摘要标记
不可作为等价工作量收益。增加预取并不保证收益，必须结合 Decode/TPOT 实测。

本地 CPU 回归不能代替 NPU 量化一致性、真实模型输出和性能验收。

2026-11-26 增加 `native_pipeline`，在 native 的共享最终 scale 布局和 C++ 任务基础上，
参考同事的提前预测、规划与 DMA 提交分离思路：

- 当前层按需请求 publish 后，立即计算下一层预测专家并暂存、发布预取请求，再等待当前层权重。
  预测使用原有 MoE 输入和 FATE/哈希路由逻辑，没有改专家数、缓存容量、预测数量或 MTP。
- 原 C++ worker 负责规划，另一条 C++ worker 负责 DMA 提交。各捕获位置拥有独立的路由和映射暂存缓冲，
  预取任务必须在对应同代按需任务提交后才能提交；零加载任务也经过相同队列。
- 每批不再调用 Host stream synchronize。加载流先搬权重/scale、再搬映射，最后用完成算子写入
  NPU 上的代际标记；原严格 wait 等待这个标记，保证完成前不能消费权重。
  Host 的“已入队”标记与设备的“可消费”标记分开，不能混用。
- eager/prefill 使用 `native_full` 的已注册批量提交；上述提前预测和异步流水仅用于捕获的 decode 图。
  原 `python`、`native`、`native_full` 路径和 `--case all` 的原三组选择保留。

实现参考 [同事的调度代码](https://github.com/yxk-fdu/vllm-ascend/tree/361c929b6b5e7034a7dbddce9a269b0ede082945)。
这里保留现有 MTE publish/wait，新增加载流完成算子，没有直接替换为同事的 ACL value wait/write。
它减少串行等待并提供重叠机会；不能仅凭代码宣称已经消除所有空泡。

新三组入口为 `--case pipeline`：Python MTE → 现有 native → native_pipeline。
每组仍在同一服务内先完成 5 次预热、20 次无 profiler/MSTX 计时，再采 profile，
默认依次运行 token5 和 token128。先运行小张量检查：同一图反复切换专家，验证
权重/scale、映射、消费位置快照、完成代际和持有 GIL 时的独立推进；失败不启动模型。
本地 CPU 回归不能代替目标 NPU 验收，目前没有本版本的服务器性能结果。

在容器内运行：

```bash
source /data/libvirt/images/l00992607/moeoffload/env.sh
cd /data/libvirt/images/l00992607/moeoffload/vllm-ascend
git pull --ff-only origin dev/moeoffload-worker-poll
bash script/run_native_moe_suite.sh --case pipeline --npu 6 \
  --output-root "$PWD/bench_results/native_pipeline_01"
```

脚本自行转入后台；查看 `native_pipeline_01/run.log`，完成后返回
`native_pipeline_01/summary.txt`。三组各自目录位于 `token5/` 和 `token128/` 下，
可视化仍集中在各 token 目录的 `profile/` 下，自动对齐并识别加载流。
分开执行时用同一新目录，每条结束后再执行下一条；默认每条都运行 token5、token128：

```bash
bash script/run_native_moe_suite.sh --case python --npu 6 --output-root "$PWD/bench_results/native_pipeline_02"
bash script/run_native_moe_suite.sh --case native --npu 6 --output-root "$PWD/bench_results/native_pipeline_02"
bash script/run_native_moe_suite.sh --case native_pipeline --npu 6 --output-root "$PWD/bench_results/native_pipeline_02"
```

仅测一种长度可在对应命令后加 `--tokens 5` 或 `--tokens 128`；两种长度可以先后运行在同一总目录。重测已有长度的完整对照时，使用下一未占用编号。

统计中 `native_pipeline` 的 `host_callback/update_weights` 只包含规划与入队；
`load_submit/copy_submit` 在另一条 C++ 线程，按相同 call ID 统计，`synchronize` 不存在，不能补零。
原始 Host 间隔、计算早晚比例及两种重统计继续输出，但此时“预取 Host 结束”是规划入队结束，
不是 DMA 完成。完成顺序检查使用 publish 与入队开始的必要约束，不再错误要求 Host 返回一定早于设备放行。
这些重统计仍是基于对齐边界的条件分析，不是新测 Decode/TPOT 收益。
加载流空泡保留全窗口的 10–5000 μs 口径；异步 DMA 已离开 Host 规划窗口，
因此不再用该窗口归因预取→按需方向，摘要会明确说明不可用。以实际 Decode/TPOT 和全窗口空泡验证收益。
全窗口仍按加载流全部设备任务计算占用，包括新增的完成算子和监控 D2H；空泡缩短不能单独证明权重带宽提高。

当前实现用于单卡 MTE、C++ LRC、普通加载流和消费者处严格等待的 decode 图重放。`host_update_backend` 默认仍为 `python`；选择 `native` 后，专家规划、ACL 搬运提交、同步与映射更新由原生线程执行，执行期间不调用 Python，也不获取 GIL。初始化和图注册仍由 Python 完成。

2026-11-25 增加 `native_full`，补齐运行时 eager/prefill 的 C++ 批量搬运提交，保留当前 `native` 作独立基线。三组含义如下：

| 配置组 | Decode 图重放 | eager/prefill 搬运提交 | scale CPU 缓冲 |
| --- | --- | --- | --- |
| `python`：Python MTE | Python 更新，C++ LRC | Python/Torch 逐项提交 | 原 Python 布局 |
| `native`：当前 native | C++ 规划、ACL 提交与同步 | Python 构造任务、Storage 字节拷贝 | 共用最终布局缓冲 |
| `native_full`：完整提交优化组 | 沿用当前 native | 初始化登记地址，C++ 整批 ACL 提交 | 复用同一份最终布局缓冲 |

新增路径参考同事仓库 `csrc/lrc_policy/native_dma.h` 的常驻地址表和 `native_dispatch.h` 的逐专家、逐字段 ACL 提交方式。prefill 的完整专家列表也在 C++ 中预建；每次只按层选择表，不重新切 Tensor/Storage 或构造每个字段的 Python 任务。eager 一次传入 `(slot, expert)` 计划，进入 C++ 后释放 GIL，直到整批提交结束。所有字段先验证，现有 stream 同步位置继续保留，mapping 与消费者严格等待的协议不变。

scale 注册允许 ND（2）与 NCHW（0）这两种基础格式编号不同，但必须通过 dtype、逐专家 shape/stride、无重叠密集布局及存储范围检查；打包格式仍不接受。权重的格式一致性检查保持严格。NPU 小张量测试同时覆盖真实的 Prefill 地址登记和字节搬运，以检查“Decode 三维分配后 reshape/transpose”与“Prefill 直接四维分配”产生的格式差异。

这里的“完整”限定为本轮权重/scale 搬运提交优化。模型初始化、eager 专家规划和图注册仍使用 Python；Decode 回调与当前 native 相同。预期可减少 eager/prefill 的提交开销，Decode 是否改善由实测决定。同事 CPU MoE 的计算准入策略、独立 DMA 队列和设备事件发布属于另一套调度协议，本轮没有移植，不能据此声称按需与预取之间的空泡已消除。

截至 2026-11-25，本次实现包含以下配套修改：

- MXFP scale 在 checkpoint 加载时直接写入最终 dtype/stride 的 pinned CPU 缓冲。native 注册地址时必须复用该缓冲，不再保留第二份 scale；不满足布局条件就报错，禁止静默分配副本。
- native 的 eager/热专家预加载与 prefill 共用这份 CPU 缓冲。prefill scale 目标池保留对应的物理布局；布局、类型一致时使用带准确槽位偏移的 Storage 字节拷贝，避免非连续 CPU scale 到连续 NPU scale 的隐式转换。
- 其他已支持量化格式若需要最终转换，逐专家替换管理器中的原缓冲；FP32 派生 scale 单独计数。它是另一种必要表示，与同一表示的布局副本分开报告。当前 DeepSeek-V4-Flash MXFP 路径没有这项派生分配。
- 原 Python 配置继续使用原分配与搬运路径。注册后的地址受现有重加载保护约束，任务完成和错误传播沿用严格 MTE 握手。

上述修改不改变专家数量、缓存容量、预取数量或 MTP 配置。性能结论需来自新旧版本实测，不能将源码完成视为收益验收。

<a id="运行初次验证"></a>

## 验证与结果读取

继续使用 `script/run_native_moe_compare.py`，默认顺序运行 Python MTE、当前 native、native_full 三组。它先运行 CPU 回归、NPU scale 字节一致性、整批 eager/prefill 提交、严格图重放及 GIL 独立推进检查，再运行性能请求和同服务内的 profile。结果统一汇总到指定目录的 `summary.txt`，保留 Decode、HTTP E2E、TTFT、TPOT、Host 函数耗时、Host 间隔及加载流空泡。

每组只启动一次模型服务：预热 → 正式计时 → 同一服务开启 profile/MSTX → 采集 → 关闭服务。计时前后检查采集状态及 Python/C++ 标记计数，要求采集关闭、标记计数不增长；原有包装与开关检查仍保留。采集阶段不重新加载权重、不重新捕获模型图，也不做第二轮预热。NPU 前置检查包含同一张图上关闭→开启→关闭原生标记的验证。显式使用 `--profile-only-from` 补采旧结果时，才单独启动采集服务。

构建自动复用：首次生成并通过检查后，在仓库的 `build/native_moe_handshake/verified_build.json` 保存源码、Python/依赖、CANN/工具链和 SoC 的指纹，以及已安装扩展和握手库的哈希。后续组、token5/token128 及新实验目录复用这套产物，打印 `BUILD_CACHE_HIT`，不再执行 pip 重装和 CMake 构建；CPU/NPU 前置检查仍会执行并写入 `build.log`。缓存位于持久构建目录，不依赖任何旧实验目录。

指纹变化、库缺失或已安装扩展被替换时才重新构建，仍使用新的 `build_XX`，避免重复链接被 AscendC 改写过的中间文件。失败构建或未通过检查的产物不会登记为可复用缓存。更新到此版本后，尚无校验记录的旧产物会触发一次构建；之后测试命令不用增加参数。

需要分开运行时，分别传 `--case python`、`--case native`、`--case native_full`，三条命令可以使用同一结果目录，逐组追加。每条命令均独立完成该组计时和 profile；`--case both` 保留原 Python/native 两组入口。单组计时验证该组请求一致性，汇总保留各组测量来源，不能把分开启动称为同次配对测量。单组计时完成后如需补采，可用 `--profile-only-from` 配合对应的 `--profile-case` 和新输出目录；三组补采传 `--profile-case all`。

完整测试使用 `script/run_native_moe_suite.sh`：后台依次运行 token 5、128，每轮均比较三组，每组 5 次预热、20 次正式请求并独立采 profile。它继承当前终端环境；在容器内执行，下面的 `--npu 6` 为物理卡号，所选 token 子目录已存在时改为下一个编号：

```bash
source /data/w00919836/moeoffload/env.sh
cd /data/w00919836/moeoffload/vllm-ascend
bash script/run_native_moe_suite.sh --case all --npu 6 \
  --output-root /home/w00919836/results/native_three_way_01
```

启动后立即返回 PID，关闭终端仍继续运行。查看实时输出及完成后的合并摘要：

```bash
tail -f /home/w00919836/results/native_three_way_01/run.log
# 全部结束后复制这个文件即可，包含 token 5、128 两轮摘要。
cat /home/w00919836/results/native_three_way_01/summary.txt
```

独立运行某一组也用此入口，默认仍测 token 5、128。以下三条共用 `native_three_way_02`，等上一条后台任务结束再执行下一条：

```bash
bash script/run_native_moe_suite.sh --case python --npu 6 \
  --output-root /home/w00919836/results/native_three_way_02

bash script/run_native_moe_suite.sh --case native --npu 6 \
  --output-root /home/w00919836/results/native_three_way_02

bash script/run_native_moe_suite.sh --case native_full --npu 6 \
  --output-root /home/w00919836/results/native_three_way_02
```

仅测一种输出长度时，在相应命令追加 `--tokens 5` 或 `--tokens 128`。单组入口允许补上同一总目录中尚未运行的组或 token 长度；重复组（包括失败后留下的目录）会在启动前被拒绝。完整 `all/both/pipeline` 入口允许复用总目录，但所选 token 子目录必须尚不存在，因此可以先测 token5，再向同一总目录补测 token128。同一总目录用 `.suite.lock` 防止并发写入，后台结束时释放锁。运行输出追加到 `run.log` / `run_details.log`；各组、各 token 和根目录的 `summary.txt` 从已保存结果重新生成，每项只列一次，不拼接历史控制台输出。

默认服务端口为 8156、独立计时端口为 18156；占用时传入 `--port` 和 `--timing-port`。native 测试入口已取消剩余磁盘空间和 inode 数量预检，完整测试、单组测试及 profile 补采均不按剩余容量提前停止；旧命令中的 `--min-profile-free-gib` 兼容接收但不再生效。实际文件写入错误仍会正常报错。profile 导出最多等 600 秒。结果位于根目录的 `token5/`、`token128/`；`status.txt` 逐组逐轮记录退出码。`BATCH_EXIT` 保留历史失败，`run.log` 中的 `LAST_JOB_EXIT` 表示刚结束的任务；摘要分别标记计时、profile 和重统计的完整性，没有测完三组时不能作为完整对照。第一种长度失败后仍尝试第二种长度。

每个 token 目录内，三组日志、命令与数据分别归档，三组可视化集中放在 `profile/`。例如：

```text
native_three_way_01/
├── run.log                         # 后台实时输出
├── summary.txt                     # token5、token128 完整汇总
├── status.txt
├── token5/
│   ├── summary.txt                 # 三组计时、Host 间隔、空泡及两种重统计方案
│   ├── run_details.log             # 逐请求JSON、前置检查与失败详情
│   ├── build.log
│   ├── python/                     # 本组summary.txt、inference.log、command.json、timing_result.json
│   ├── native/                     # 同上，另含 profile.log、profile_counters.json 等
│   ├── native_full/                # 每组均保留独立 profile 报告及 bubble_details.log
│   ├── profile/
│   │   ├── python/<采集目录>/
│   │   ├── native/<采集目录>/
│   │   └── native_full/<采集目录>/
│   └── prefetch_overlap.json       # 三组计算早/晚完成与重统计的逐样本数据
└── token128/                       # 结构与 token5 相同
```

导入对应组的 `<采集目录>` 即可查看已对齐的可视化。单组测试也使用相同结构，只生成所选组。旧版平铺的日志目录仍支持补采及离线分析，不需要手动搬文件。

常规测试的服务输出全程写入本组 `inference.log`，`profile.log` 记录采集阶段的控制与分析信息；它不再表示第二次模型启动。返回结果仍只需根目录的 `summary.txt`。

原 `run_native_moe_compare.py` 入口保留，可按 `--case`、`--max-tokens` 和 `--output-dir` 前台独立执行。计时阶段关闭 profiler/MSTX；profile 使用同次时钟对齐并自动识别加载流。`native_full` 必须同时出现原生图任务完成、共享 scale 校验和 `FULL_SUBMIT executed=` 记录，防止只注册但未执行新路径的测试被接受。

每次任务结束后，脚本默认重新生成 `summary.txt`，Python/native 分开运行时也一样，无需额外开关。摘要包括以下已完成的分析；失败或缺失阶段单独标记，不补零，也不删除已完成的计时数据：

- Host 函数与分项耗时，以及原始预取→按需间隔。
- 计算相对于预取 Host 结束的早/晚、不确定、无法识别样本数量、占比和间隔均值。
- 方案 1：删除明确晚完成样本；方案 2：扣除这些样本从预取结束至计算到达的经过时间。
- 两方案的保留样本数、均值及相对原始均值变化，分别保留直接判定和保守判定。早、不确定、无法识别样本保留原值，不另加 IQR 或时长截断。

逐样本结果保存为 `prefetch_overlap.json`，详细解析输出为 `prefetch_overlap_details.log`。计算边界不足时明确输出 `OVERLAP_FAILED` 或部分覆盖状态，已有计时、间隔和 profile 保留；条件坐标估算继续标明顺序检查未通过，不能当成精确测量或新的 Decode 收益。`--skip-profile` 不产生这两种方案的数据，会明确标记缺失。

旧摘要混入重复输出或失败堆栈时，等后台任务结束后执行下面一条命令即可整理，不重跑实验、不解析大 trace、不查询 NPU：

```bash
python -u -B script/summarize_native_moe_results.py /home/w00919836/results/native_three_way_02
```

命令直接打印核心表格，并更新根目录、各 token 和各组的 `summary.txt`。旧版原始摘要自动归档到同目录 `run_details.log`，各组 JSON、profile 和原日志不删除。返回根目录 `summary.txt` 即可；若只返回一组，可用对应的 `token5/native/summary.txt` 等文件。整理仅重排已有统计，缺失的 profile 或重统计不会自动补采。

已完成的旧结果可直接离线补算，无需重新加载模型或采集：

```bash
python -u -B script/reanalyze_native_prefetch_overlap.py \
  /home/w00919836/results/native_shared_scale_python_01 \
  /home/w00919836/results/native_shared_scale_native_01 \
  --output-dir /home/w00919836/results/native_shared_scale_overlap_01
```

该命令把核心表格直接打印到终端，并保存到新分析目录的 `summary.txt`；不修改原 profile 和旧摘要。目录已存在时改用下一个未占用编号。

新版 `NATIVE_SCALE_MEMORY` 记录会出现在计时与 profile 的摘要中：

| 字段 | 含义 |
| --- | --- |
| `policy=shared_final_layout_v1` | 本次共用最终布局缓冲的实现标识 |
| `duplicate_bytes` | 相同 scale 表示的额外布局副本；必须为 0 |
| `reused_bytes` | native 直接复用的 CPU scale 数据字节数 |
| `replaced_bytes` | 其他量化格式替换原缓冲的数据字节数；不与旧缓冲长期并存 |
| `derived_bytes` | 必要的 FP32 派生表示占用；MXFP 本次应为 0 |

缺少该记录或重复副本不为零时，脚本停止验收。`scale_buffer_bytes` 旧字段保留用于兼容，当前只计额外派生表示；不能据此推算进程 RSS 或 pinned allocator 的缓存占用。

### Host 线程绑核

在原测试命令追加 `--host-cpus auto`，给 MTE 规划线程和 `native_pipeline` 的 DMA 提交线程分别绑定一个物理核。其他 MTE 组只绑定已有的规划线程；不增加线程。默认 `--host-cpus none` 保持原来的调度方式，轮询仍为 `allocated/atomic/yield`，NUMA 内存策略、加载流程和计时方法不变。

自动选择只使用当前进程允许的 CPU，优先选同一 NUMA 节点的两个不同物理核，避开同核的两个超线程。它按拓扑选核，不检测其他进程占用，也不保证是离 NPU 最近的核。已知合适的 CPU 编号时，可用 `--host-cpus 62,63`，依次指定规划线程和提交线程；编号必须在允许集合内且属于不同物理核。绑核不独占 CPU，也不改变其他线程的亲和性。

沿用当前容器的 `env.sh` 和工作目录，后台运行绑核后的 `native_pipeline`，默认依次测 token 5 和 128：

```bash
bash script/run_native_moe_suite.sh --case native_pipeline --npu 6 \
  --host-cpus auto --output-root ./bench_results/native_pipeline_bind_01
tail -f ./bench_results/native_pipeline_bind_01/run.log
```

只测一种长度时追加 `--tokens 5` 或 `--tokens 128`。结果仍分别保存在 `token5/native_pipeline/`、`token128/native_pipeline/`，可视化在各 token 的 `profile/native_pipeline/`。根目录 `summary.txt` 包含实测绑定的 CPU 列表和原有性能数据。扩展源码变化后会自动重编译一次，之后继续复用缓存。

启动时验证两个线程的实际亲和性，失败会在正式请求前停止；`HOST_AFFINITY_VERIFIED` 表示核对成功。NPU 前置检查也会用选中的核验证原有字节拷贝、mapping、严格完成和图重放。若单独比较绑核收益，应使用相同 `native_pipeline` 配置，在新结果目录中运行 `--host-cpus none` 作对照。

### 等待空闲内存并自动重试

容器内激活原 `env.sh` 后，在项目目录执行一次：

```bash
python -u -B script/run_native_moe_memory_retry.py --npu 6 \
  --output-root ./bench_results/native_pipeline_retry_01
tail -f ./bench_results/native_pipeline_retry_01/run.log
```

脚本自动转入后台，每 30 秒读取 `numactl -H`。在当前进程允许的节点中，选择空闲内存严格大于 `100000 MB`、且有两个可用物理核的节点；多个节点满足时优先选空闲内存最多的。测试的内存与 CPU 范围绑定到该节点，Host 规划线程和 DMA 提交线程分别绑到其中两个物理核。启动循环时不必再套 `numactl`；如果终端已限制 CPU/内存节点，脚本会遵守这些限制。该门槛用于决定何时尝试，不能保证驱动的大块锁页分配一定成功。

默认运行 `native_pipeline`，先 token5，成功后再 token128，沿用 5 次预热、20 次正式请求和同服务 profile 采集。失败后先结束并回收本次启动的服务及子进程，再删除本次失败的 `token5/` 或 `token128/`，执行一次等价于 `echo 1 > /proc/sys/vm/drop_caches` 的写入，然后等待下一次检查。日志记录 `DROP_CACHES_PASS`；若无写入权限则记录 `DROP_CACHES_FAILED` 并继续检测重试。等待内存期间不反复清缓存。token128 失败不会删除或重跑已成功的 token5。两种长度都成功后自动退出。无需重复执行启动命令。

输出目录必须是尚未使用的新目录，已有时换 `_02` 等编号。结果布局保持 `token5/native_pipeline/`、`token128/native_pipeline/` 和各 token 的 `profile/native_pipeline/`；最终返回根目录 `summary.txt`。实时进度在 `run.log`，最近一次失败的简短日志在 `last_failure.log`。手动停止使用启动时打印的 `kill -TERM PID`；停止后保留现场，不继续重试。

### 预取已完成时的并行规划快路径

`parallel2_fast` 在原 `parallel2` 上启用 `native_parallel_completed_fastpath=true`（默认关闭，仅支持并行 native）。按需取得本次预取的计划后，在原状态锁内检查完成状态：预取已完成时，直接执行原 `plan()`，跳过额外的在途专家保护集合和可用槽位扫描；预取仍在途时沿用原路径。映射刷新、拷贝提交、严格完成同步及最终缓存提交均保留。

两组在同一批次比较，token128、5 次预热、20 次正式计时及同服务单独采集 profile：

```bash
numactl --membind=1 python -u -B script/run_native_overlap_suite.py \
  --npu 1 --tokens 128 --variant parallel2 parallel2_fast \
  --host-cpus 63,62 --output-root bench_results/native_parallel_fast_01
```

NPU 与 CPU 编号按服务器实际配置选择。结果保存在 `token128/parallel2/` 与 `token128/parallel2_fast/`，各组 profile 位于其 `profile/native/`；根目录 `summary.txt` 包含正式性能、Host/加载流数据、逐对专家加载及同工作量耗时分解。`COMPLETED_FASTPATH` 报告快路径实际命中数，缺少标记不当作零命中。原 native、prefetch2、parallel2 默认不启用此优化。

CPU 回归覆盖两种路径的在途依赖、槽位不足、失败传播，以及 100 步变化的专家需求下权重和映射一致性。测试入口先做小张量 NPU 完成分支图回放校验，再运行模型；目标机器性能尚需实测，不能由 CPU 测试推断。

### 可选标准 ACL 专家锁页分配

当默认 Torch 锁页分配出现 `aclrtMallocHostWithCfg 207001` 时，可先执行
`script/probe_legacy_host_pool.py` 验证标准 `aclrtMallocHost` 的完整专家池分配及异步 H2D。
它仍申请锁页内存，不会自动退回普通 pageable 内存。不同驱动和内存状态下能否成功需要实测。

在对照入口增加 `--expert-host-allocator acl_legacy`，会将
`expert_offload_config.expert_host_allocator` 设置为 `acl_legacy`；默认 `torch` 保持原路径。
替换专家权重、scale 和 KV block table/slot mapping 的 CPU 锁页分配，
不替换 MTE 握手、专家 ID、分数等请求缓冲。block table 保留零初始化、可变 Tensor、
NumPy 共享视图以及上游 `copy_to_gpu/copy_to_cpu` 方法；不改变 NPU KV cache 的容量。
native 的原生拷贝提交、完成等待和缓存策略保持原逻辑。
外部分配的 Tensor 可能不被 Torch 的 `is_pinned` 识别，因此按分配器持有的实际地址范围验证
scale 的锁页来源并复用原布局，不为解决识别问题另建 scale 副本。
Tensor/storage 引用保持内存所有权，关闭分配器前等待设备完成，仍存活的视图不会悬空。

入口自动先验证小规模 Tensor 生命周期、Torch storage 拷贝、原生 H2D、scale 复用，
以及 block table 的全量/部分 H2D、D2H 和更新 CPU 内容后的图重放，
通过后才加载模型。两组必须采用相同分配配置并使用新结果目录；分配方式写入结果和 summary。
Torch eager/prefill 对外部内存的处理与默认分配器可能不同，不能直接与旧分配方式的历史性能混算。
完整池验证通过不等于模型验证通过，也不保证当时内存状态能长期保持。

```bash
numactl --membind=1 python -u -B script/run_native_overlap_suite.py \
  --npu 3 --tokens 128 --variant parallel2 parallel2_fast \
  --host-cpus 63,62 --expert-host-allocator acl_legacy \
  --output-root bench_results/native_parallel_legacy_01
```

### 多行预测和双流搬运对照

在已有 token128 结果目录上运行离线分析。命令仅读取已有数据，另存
`dma_overlap.txt` 和 `dma_overlap.json`。使用同一次采集的校准和加载流标记。

```bash
python -u -B script/analyze_native_dma_overlap.py --run-dir bench_results/native_parallel_gain_01
```

按层、访问顺序、需求行数和专家集合对照预取上限，统计新增预取、减少的按需加载及驱逐重载。
按层选上限的前后半验证只用于筛选候选策略，不模拟跨轮缓存状态。比较串并行时按同层相同工作量加权，
将提交至同步返回的窗口分为 MEMCPY、其他流任务及空闲。两流重叠时长在并集中只计一次。
尾部空闲可能包括调度和时钟误差，单看同步时长无法判断 DMA 带宽。

新组沿用 native 三行预测、已完成预取的快速判断和原始按需路由，默认关闭以下两项。

- `parallel2_router` 在非哈希层按目标门控激活函数和校正偏置对预测候选排序。
  `native_prefetch_router_scores` 仅用于单卡 native 并行组图多行预测，要求单组门控。
  哈希层仍查表。实际路由、权重和每层最多搬运的专家数不变。
- `parallel3_staged` 保留按需提前规划和在途槽位保护。开启 `native_parallel_stage_copy`
  后，有新专家要搬运时，按需线程等预取同步返回再提交。等待时间在 `prefetch_copy_gate`
  中单列，已计入提交前时间。两项都可以在上限 2 或 3 下使用，组合后缀为 `_router_staged`。

在空闲的设备和未占用的结果目录下进行对照。仅比较输出文本和 token 数一致的组。

```bash
numactl --membind=1 python -u -B script/run_native_overlap_suite.py \
  --npu 3 --tokens 128 --host-cpus 63,62 --expert-host-allocator acl_legacy \
  --variant parallel2_multi parallel2_router parallel3_multi parallel3_staged \
  --output-root bench_results/native_parallel_gain_02
python -u -B script/analyze_native_dma_overlap.py --run-dir bench_results/native_parallel_gain_02 --staged --caps 3
```

第二条命令对比相同预取上限下直接提交与错开提交，结果另存 `dma_staged.txt` 和 `dma_staged.json`。
以总过程和正式 Decode 判断是否获益，避免将同步等待转移至提交前误判为优化。

### 提前提交与第三个预取专家的独立对照

两项试验默认关闭，都沿用多行预测、按需提前规划和原有的权重就绪检查。

- `parallel3_event` 开启 `native_parallel_device_ordered`。预取线程提交搬运并记录事件后，按需线程即可提交等待和缺失权重的搬运。按需流等待预取流的事件后再搬运，避免两条流同时搬运权重。预取没有加载时跳过事件，按需没有加载时仍消费已有事件。上限 2 也可用 `parallel2_event`。
- `parallel3_vote` 开启 `native_parallel_vote_third`。保留排名靠前的两个缺失专家，仅当第三个缺失专家被至少两行预测选中时才预取。每行最多计一票。若路由需要被跳过的专家，按需阶段仍会补齐。统计分开显示被保留和跳过的第三候选有多少被本次按需使用。

```bash
numactl --membind=1 python -u -B script/run_native_overlap_suite.py \
  --npu 3 --host-cpus 63,62 --expert-host-allocator acl_legacy --tokens 128 \
  --variant parallel2_multi parallel3_vote parallel3_multi parallel3_event \
  --output-root bench_results/native_parallel_gain_04
```

用同批次的 `parallel3_multi` 对照设备等待时的提前提交比例、双流搬运交集和同工作量下的总过程。
`parallel3_vote` 分别与固定上限 2 和 3 比较按需命中、传输量和正式 Decode。
对比前检查输出及 token 数一致性。同一次命令指定两个同上限的设备等待组与直接提交组时，自动将设备对照合入汇总，另存 `dma_event.txt` 和 `dma_event.json`。

### 单卡 H2D 带宽参考测试

激活现有环境，在已安装 native 扩展的仓库根目录执行
`numactl --membind=1 python -u -B script/probe_native_h2d.py --npu 3`。
无需启动模型，使用 204 MiB ACL 锁页源和 102 MiB NPU 目标，结果保存在
`bench_results/native_h2d_01` 等自动递增目录。

每个专家按 8、4、0.5、0.25 MiB 分四段。`bulk` 和 `bulk_burst` 使用连续源，`bulk_dual` 将连续源平分给两条流。
`native_8`、`native_dual`、`native_event` 使用相同的分段源，分别单流搬运、双流独立搬运和双流按事件顺序搬运。
一个 Host 线程发起拷贝，从首次提交前到两条流均完成只计一次墙钟时间。
取连续块最快组的平均速率作为本次参考，实际值受 NUMA、卡和同机负载影响。该测试不测硬件标称峰值，也不复现模型的双线程调度。

### 同机复测 H2D 和模型搬运带宽

在已安装 native 扩展的项目根目录执行 `numactl --membind=1 python -u -B script/run_native_h2d_retest.py`。
默认物理卡 3、Host 核 63 和 62、ACL 锁页分配。脚本在模型测试前后各运行一次上述带宽测试。
默认依次运行标准并行组 `parallel2_fast` 和 `parallel2_fast_event`。两组都使用单行预测、预取上限 2、预取完成时快速规划、输出 128 token。
后者只增加设备侧 Event 等待，按需可提前提交，实际搬运排在预取后面。独立测试模拟预取 2 个、按需 6 个，模型统计使用实际加载字节数。
如需原多行对照，追加 `--multi3`，运行 `parallel3_multi` 和 `parallel3_event`，独立测试按 3 个和 5 个专家分配。
每组预热 5 次，关闭采集计时 20 次，再用同一服务单独采集一次。每次新建 `bench_results/native_h2d_retest_01` 等递增目录。
只需查看顶层 `summary.txt`，详细记录在 `h2d_before`、`model`、`h2d_after`。

先报告各组全部有效配对，再按层和相同工作量加权对照。专家字节总量分别除以双流拷贝时间并集、首个非空提交到最后非空同步返回的跨度和整对 Host 跨度。
前两项排除两侧均未加载的样本，整对时间包括零加载。模型拷贝时间取自对齐后的加载流 MEMCPY 窗口，包含窗口裁剪误差。
前后连续块参考相差超过 5% 时不判断是否接近。其余情况结合时间轴平移敏感性与前后参考，按 ±5% 作描述性比较。
该范围不能代表物理链路上限。若搬运期间接近参考而整对吞吐较低，可进一步核查提交间隔与等待时间。

### 标准并行组双流同时搬运时的带宽

运行 `python -u -B script/measure_native_decode_bandwidth.py`，只读 `native_h2d_retest_02/model/token128/parallel2_fast`。
可用 `--run` 指定包含 `model` 的其他同配置实验目录。结果写入 `bench_results/native_decode_bandwidth_01/summary.txt` 等递增目录。
脚本只读取真实模型的 Decode 采集。先校验加载流和逐次提交的专家字节数，再按设备时间求交集。
适用于单卡 W4A8 四段拷贝，缺少逐笔字节字段时按注册顺序恢复 8192、4096、512、256 KiB。

同窗统计将有交集的完整拷贝按时间连通性分组。两条流各自的总字节数除以相同的窗口总时长，按交集占窗口时长的比例筛选。
100% 行只含同步起止的窗口，其他行包含少量独占时间。各行是累计筛选，覆盖率按交集时长计算。
单流统计只取整笔都落在对侧搬运期间的任务，需与同大小独占任务比较。两侧样本时段可能不同，不能相加。

全交集估算分别假定单笔拷贝匀速、或按同流同大小独占速率扣除非重叠段字节。后一种假设如导致负余量则不报告该结果。
没有中途字节进度时，无法从跨界拷贝精确还原完整交集内的吞吐。没有合格窗口时用横线表示缺失。

### 区分独占和并发 H2D 带宽

运行 `numactl --membind=1 python -u -B script/measure_native_h2d_overlap.py --npu 3`。
默认读取 `bench_results/native_h2d_retest_02` 的标准组与 Event 组，其他批次可用 `--run` 指向其顶层目录。
无需重跑模型。结果保存在 `bench_results/native_h2d_overlap_01` 等递增目录下的 `summary.txt`。

独立测试用两个专用流，分别按 2 个和 6 个专家分批，每次按 3 批预取对 1 批按需持续供给等量字节。
每轮先测两流分别独占，再测并发，轮换提交顺序。只用设备时间，公共窗口包含两条流各自首末任务之间的间隙。
用完整落入窗口和触及窗口的拷贝分别给出吞吐下界和上界，同时报告实际 MEMCPY 交集占公共窗口的比例。

只补算已有模型采集时，运行 `python -u -B script/measure_native_h2d_overlap.py --model-only`，无需 NPU。
预取和 Prefill 共用加载流。脚本按同一采集中的流 ID、Host 调用编号、提交至同步返回区间和专家字节数定位 Decode 的四段拷贝。
校准余量采用时间轴包络宽度加 1 μs，要求按时间正反向匹配得到相同的任务，包含首尾未配对调用。
汇总列出两条流在首批之前、批次之间和末批之后排除的拷贝数，不将这些拷贝直接归为 Prefill。
只用完全没有与另一条流重叠的专家计算独占速率。交集内的字节按完整任务与跨界任务计算范围。
若没有单次拷贝的明确字节数，则按四段合计 12.75 MiB 的专家计界。界过宽时无法确定交集的实际带宽。
专项测试不包含模型计算，不能将其结果直接代入模型短时重叠区间。

## 同层预取与按需的成本分解

在已加载项目环境的 `vllm-ascend` 根目录运行。默认命令只读 `bench_results/native_h2d_retest_02/model/token128/` 的标准上限 2 和 Event 两组，不启动服务。也可用 `--source` 指向同一批次、含 `token128/` 的结果根目录。

```bash
python -u -B script/analyze_native_parallel_cost.py
```

需要控制服务先后顺序时，下面的命令只使用真实模型，独立于历史采集。默认使用物理 NPU 3、NUMA 节点 1、CPU 63 和 62，沿用 `acl_legacy`。上限固定为 2，最多 3 行预测。第一轮依次执行 `prefetch2_multi`、`parallel2_multi`、`parallel2_event`，第二轮反序。每组 5 次预热、20 次无采集计时、同一服务 1 次 profile，沿用原套件的恢复和校验。

```bash
python -u -B script/analyze_native_parallel_cost.py --retest --npu 3 --numa 1 --host-cpus 63,62
```

三个硬件参数仅用于 `--retest`，可单独指定，正反两轮使用相同设置。`--npu` 指定物理卡号。`--numa` 仅设置 `numactl --membind`，切换内存节点时不会自动更换 CPU。`--host-cpus` 依次指定主工作线程和并行按需线程的 CPU 编号，也支持 `auto` 和 `none`。例如，若节点 0 上的 31、30 是可用的不同物理核，可用 `--numa 0 --host-cpus 31,30`。

服务端口和采集控制端口默认分别为 `8156` 和 `18156`。端口冲突时可在复测命令末尾加 `--auto-ports`，或用 `--port 8157 --timing-port 18157` 手动指定。两种方式不能混用。自动选择只保证探测时端口空闲，两轮共用同一对端口。每轮开始前重新检查，发现占用时在顶层摘要中报告端口，保留原服务。

每次新建 `bench_results/native_parallel_cost_XX/`，只需查看顶层 `summary.txt`。重测的完整指标与原始日志保存在各轮子目录。检查同层、层内访问序号、需求专家 ID 集合、行数、两阶段加载 ID 集合、字节与缓存计数一致的配对。每次 Host 提交到同步返回的窗口按校准余量向两端扩展，正向和反向匹配必须得到相同的整笔拷贝。不能唯一归属时不强行匹配。跨服务核对输出摘要、用量和实验配置，未通过时不合并两轮结果。补测可用任意空闲卡。汇总保留物理卡号，按对照顺序标注跨卡或轮间换卡，斜杠分隔各轮。卡号不同不阻止统计，解读跨卡差值时需考虑硬件和负载差异。

“有交集”和“无交集”按直接并行组的设备拷贝分类，贡献等于该类平均差乘以该类配对占比。只用它们定位差异，不能视为随机分组。比较正式 Decode 时先看正反两轮方向，再核对实际搬运量和并集。设备时间并集不要求知道跨界拷贝的中途字节进度，不能从中推出交集内瞬时带宽。

### 按层调整预取上限

```bash
python -u -B script/analyze_native_parallel_cost.py --retest --layer-sweep --npu 1 --numa 1 --host-cpus 63,62 --auto-ports
```

在相同的三行预测配置下，串行和并行分别测试固定上限 2 与按层上限 2/3。四组按正反顺序各运行一轮。每组在同一服务内预热 5 次、正式计时 20 次，再单独采集一次 128 token 请求。原命令不加 `--layer-sweep` 时保持原三组对照。

`expert_offload_config.native_prefetch_extra_layers` 默认不启用。实验使用前次实测筛出的目标 MoE 层（从 0 编号）1、2、10、22、24、30、38、42。仅这些层的 native Decode 预取任务允许多加载 1 个专家。组图时确定上限，按需任务及缓存容量保持不变。

查看顶层 `summary.txt`。比较预取策略时，按同层、同访问序号、同按需专家集合及行数匹配，保留加载变化。核对各层实际加载第 3 个专家的次数、命中率、驱逐后重载、总搬运量及 Host 总过程。比较并行与串行时再匹配实际加载。正反两轮的额外 ΔDecode 等于按层版的并行减串行时延差，再减去固定版的同一差值。负值表示按层调整扩大了并行收益。最终时延以正式计时为准。

离线复算时使用 `--layer-sweep --source bench_results/native_parallel_cost_XX`，也可指定其中一轮目录。

### 在预取与按需并行时错开大权重搬运

运行以下命令比较三组真实模型，物理卡号可改为当前空闲卡。沿用上面的 NUMA 和绑核设置。只测一轮 token128，每组启动一次服务。

    python -u -B script/analyze_native_parallel_cost.py --retest --fence-sweep --npu 1 --numa 1 --host-cpus 63,62 --auto-ports

三组使用相同的按层预取上限、三行预测、双线程、双流和最终就绪检查。仅对上面指定的 8 层调整设备侧顺序。配置项 native_parallel_layer_fence 默认为 off，要求启用按层上限和并行快速路径才能选择 full 或 weights，不能与全层事件、Host 延后提交或投票策略叠加。

| 组 | 设置 | 选中层的按需流何时可以开始搬运 |
| --- | --- | --- |
| parallel2_layered | off | 按需提交后直接搬运 |
| parallel2_layered_full | full | 预取流完成最后一段 scale 后 |
| parallel2_layered_tail | weights | 预取流完成最后一个专家的 w13 和 w2 后，可与该专家的 scale 重叠 |

事件只约束按需流。Host 仍可提前规划和排队，不需要等预取同步返回。预取没有加载时不记录事件。按需没有加载时仍消费本轮已记录的事件。两侧搬运均完成后才能发布最终映射。

顶层 summary.txt 按同需求、同实际加载比较，输出选中层两侧大权重的交集、最后一个专家的 scale 与按需权重的交集。用设备时间核对事件边界，按四段拷贝顺序识别权重和 scale。先看两流搬运并集及批间空档是否合计缩短，再看同层总过程和正式 Decode。只减少单流同步时长不足以说明收益。离线分析使用 --fence-sweep --source 指向本次结果根目录或 round_01。


<a id="验证状态"></a>

本地 CPU 测试覆盖加载分片顺序、原缓冲地址复用、prefill/eager 非零槽位、布局不匹配拒绝、替换后旧缓冲释放和原生任务执行。NPU 检查已集成到原测试入口；需要在目标服务器上运行后才能确认新版本的模型输出与性能。既有实验数据仍对应当时版本，不回填为本次改动的效果。
