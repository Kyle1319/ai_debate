from openai import AuthenticationError, APIConnectionError, APITimeoutError, OpenAI
import os
from dotenv import load_dotenv
from datetime import datetime
import time

load_dotenv()
# os.environ["http_proxy"] = "http://localhost:7890"
# os.environ["https_proxy"] = "http://localhost:7890"
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("错误：未找到API密钥")
    print("请检查：1. .env文件是否存在 2. 文件中是否有'OPENAI_API_KEY=你的密钥'")
    exit()

try:
    client = OpenAI(
        api_key=api_key,
        timeout=60.0
    )

except Exception as e:
    print(f"初始化OpenAI客户端失败:{str(e)}")
    exit()

def create_debate_agents(topic, position_a, position_b, total_rounds=5):
    """
    创建两个立场不同的辩论智能体并进行辩论
    
    参数:
    - topic: 辩论主题
    - position_a: 智能体A的立场
    - position_b: 智能体B的立场
    - total_rounds: 总辩论回合数，默认为5
    """
    # 智能体A
    system_a = f"""
    你是辩论智能体A，在"{topic}"这个主题上持有的立场是："{position_a}"。
    你是一位熟练的辩论者，能够：
    1. 提出支持自己立场的逻辑论点
    2. 回应对手的反驳论点
    3. 保持回应简洁但有说服力（8-10句话）
    4. 避免重复自己的观点
    5. 聚焦于主题和对手的观点
    6. 通过引用相关数据和研究来增强论点的可信度（重要）
    7. 拥有缜密的逻辑，说理严谨
    始终直接回应智能体B的上一个论点。
    用中文回应。
    """
    # 智能体B
    system_b = f"""
    你是辩论智能体B，在"{topic}"这个主题上持有的立场是："{position_b}"。
    你是一位熟练的辩论者，能够：
    1. 提出支持自己立场的逻辑论点
    2. 回应对手的反驳论点
    3. 保持回应简洁但有说服力（8-10句话）
    4. 避免重复自己的观点
    5. 聚焦于主题和对手的观点
    6. 擅长举例论证和运用修辞，语言优美（重要）
    7. 语言说服力强，有打动人心的力量
    始终直接回应智能体A的上一个论点。
    用中文回应。
    """

    history_a = [{"role": "system", "content": system_a}]
    history_b = [{"role": "system", "content": system_b}]
    full_debate_history = []

    # 记录对话
    debate_record = []
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    debate_record.append(f"辩论开始时间: {start_time}\n")
    debate_record.append(f"辩论主题: {topic}\n")
    debate_record.append(f"立场A: {position_a}\n")
    debate_record.append(f"立场B: {position_b}\n")
    debate_record.append("-----------------------------------\n")
    
    print(f"辩论主题：{topic}")
    print(f"立场A：{position_a}")
    print(f"立场B：{position_b}")
    print("辩论开始！\n")
    print("-----------------------------------")

    # 辩论开始
    try:
        # 智能体A先发言
        print(f"\n回合1 - 观点提出")
        debate_record.append(f"\n回合1 - 观点提出\n")

        history_a.append({"role": "user", "content": "开始辩论，请提出你的主要论点。"})
        response_a = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=history_a,
            temperature=0.8
        )
        arg_a = response_a.choices[0].message.content
        history_a.append({"role": "assistant", "content": arg_a})
        full_debate_history.append(("A", arg_a))

        print(f"智能体A: {arg_a}\n")
        debate_record.append(f"智能体A: {arg_a}\n")

        print("\n")

        # 智能体B回应
        history_b.append({"role": "user", "content": f"智能体A刚刚说：{arg_a}\n请回应这个论点。"})
        response_b = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=history_b,
            temperature=0.8
        )
        arg_b = response_b.choices[0].message.content
        history_b.append({"role": "assistant", "content": arg_b})
        full_debate_history.append(("B", arg_b))

        print(f"智能体B: {arg_b}\n")
        debate_record.append(f"智能体B: {arg_b}\n")

        # 继续辩论
        for round_num in range(2, total_rounds + 1):
            # 根据不同回合设置不同的辩论阶段和提示
            if round_num <= 3:
                stage = "观点陈述与驳论"
                stage_prompt = "用新的观点回应这个论点，避免重复，可进行反驳。"
            elif round_num == 4:
                stage = "综合前三回合辩论"
                # 准备前三回合的完整回顾
                context_summary = "请综合前三回合的所有论点进行辩论。"
                context_summary += "回顾："
                for i, (agent, content) in enumerate(full_debate_history):
                    context_summary += f"\n回合{i//2 + 1}，智能体{agent}：{content[:50]}..."
                stage_prompt = f"{context_summary}\n基于以上所有讨论，回应对方观点并强化自己的立场。"
            else:  # round_num == 5
                stage = "总结陈述"
                stage_prompt = "这是最后一轮，请总结你的主要观点，并对整个辩论进行总结陈述，强调你的立场的优势。"
            
            print(f"\n回合{round_num} - {stage}")
            debate_record.append(f"\n回合{round_num} - {stage}\n")
            
            # 智能体A回应
            prompt_a = f"""
            智能体B刚刚说：{arg_b}
            {stage_prompt}
            """
            history_a.append({"role": "user", "content": prompt_a})
            response_a = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=history_a,
                temperature=0.8
            )
            arg_a = response_a.choices[0].message.content
            history_a.append({"role": "assistant", "content": arg_a})
            full_debate_history.append(("A", arg_a))
            
            print(f"智能体A: {arg_a}")
            debate_record.append(f"智能体A: {arg_a}\n")
            
            print("\n")

            # 智能体B回应
            prompt_b = f"""
            智能体A刚刚说：{arg_a}
            {stage_prompt}
            """
            history_b.append({"role": "user", "content": prompt_b})
            response_b = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=history_b,
                temperature=0.8
            )
            arg_b = response_b.choices[0].message.content
            history_b.append({"role": "assistant", "content": arg_b})
            full_debate_history.append(("B", arg_b))

            print(f"智能体B: {arg_b}\n")
            debate_record.append(f"智能体B: {arg_b}\n")

            time.sleep(2)  # 确保每轮之间有间隔

    except AuthenticationError:
        error_msg = "密钥错误：API密钥无效或已过期"
        print(error_msg)
        debate_record.append(f"\n错误：{error_msg}\n")
    except APIConnectionError:
        error_msg = "网络连接错误：无法连接到OpenAI服务器"
        print(error_msg)
        debate_record.append(f"\n错误：{error_msg}\n")
    except APITimeoutError:
        error_msg = "请求超时：服务器未在规定时间内响应"
        print(error_msg)
        debate_record.append(f"\n错误：{error_msg}\n")
    except Exception as e:
        error_msg = f"其他错误：{str(e)}"
        print(error_msg)
        debate_record.append(f"\n错误：{error_msg}\n")
            
    finally:
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        debate_record.append(f"\n-----------------------------------")
        debate_record.append(f"辩论结束时间：{end_time}")

       
        filename = f"debate_record_{datetime.now().strftime('%Y%m%d_%H-%M-%S')}.txt"
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, filename)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.writelines(debate_record)
            print(f"\n辩论记录已保存到: {file_path}")
        except Exception as e:
            print(f"保存辩论记录失败: {str(e)}")

if __name__ == "__main__":
    debate_topic = "钱是否是万恶之源"
    agent_a_position = "支持钱是万恶之源"
    agent_b_position = "反对钱是万恶之源"

    create_debate_agents(
        topic=debate_topic,
        position_a=agent_a_position,
        position_b=agent_b_position,
        total_rounds=5  # 总回合数设置为5
    )
