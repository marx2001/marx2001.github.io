# frozen_string_literal: true

require "cgi"

# Use the converted text so markup, code and math never become a raw excerpt.
module PostDigest
  module_function

  GENERIC = /\A(?:Experience Sharing|Daily Life|Plan and Realization|Scripts made by myself|Literature Sharing.*|Submition steps)\z/i
  NON_PROSE = /<!--.*?-->|<(pre|style|script|table|figure)\b[^>]*>.*?<\/\1>/im
  PRIVATE = /密码|口令|账号|帐号|密钥|秘钥|邮箱|邮件|电话|手机号|微信|住址|身份证|私人|保密|稿件编号|投稿编号|password|token|@|\d{7,}/i
  PERSONAL = /考试|成绩|导师|申请|家里|工资|生活|身体|医院|体重|吃饭|睡觉|出门|上午|下午|晚上|日程|作息/
  FRAGMENT = /\\|[$={}#\x60]|\w_\w|\*{2}|https?:|(?:[A-Za-z]:|\/\w+)\/|\.(?:py|ipynb|sh|dat)\b|\b(?:conda|pip|ssh|sbatch)\b/i
  DATE_OR_TIME = /(?:19|20)\d\d[.\/年-]\d{1,2}[.\/月-]\d{1,2}|\d{1,2}月\d{1,2}日|\d{1,2}[:：]\d{2}/
  RESEARCH = /计算|模型|理论|晶|能带|拓扑|量子|物理|磁|对称|电子|参数|声子|相图|材料|结构|极化|拟合|收敛|自洽|势函数|超胞|原子|机器学习|铁电|哈密顿|VASP|Wannier|DFT|DMI|TB2J|AIMD/i

  def plain_text(html)
    text = html.gsub(/<code\b[^>]*>.*?<\/code>/im, " ").gsub(/<[^>]+>/, "")
    CGI.unescapeHTML(text).delete("\u200B").gsub(/[[:space:]]+/, " ").strip
       .gsub(/(?<=\p{Han}) (?=\p{Han})/, "")
  end

  def shorten(text)
    return text if text.size <= 90

    excerpt = text[0, 89]
    stop = excerpt.rindex(/[，；。！？、\s]/)
    excerpt = excerpt[0...stop] if stop && stop >= 55
    excerpt = excerpt.sub(/[（(][^）)]*\z/, "") if excerpt.count("（(") > excerpt.count("）)")
    "#{excerpt.rstrip}…"
  end

  def excerpt(post)
    data = post.data
    custom = plain_text(data["summary"].to_s.gsub(NON_PROSE, " "))
    return shorten(custom) unless custom.empty? || [PRIVATE, GENERIC, FRAGMENT].any? { |pattern| custom.match?(pattern) }

    subtitle = plain_text(data["subtitle"].to_s.gsub(NON_PROSE, " "))
    subtitle = "" if [GENERIC, PRIVATE, PERSONAL, FRAGMENT, DATE_OR_TIME].any? { |pattern| subtitle.match?(pattern) }
    categories = Array(data["categories"])
    # Do not extract diary prose or schedules into a public-facing list.
    return shorten(subtitle) if categories.include?("life")

    log = categories.include?("sci-log")
    body = post.content.gsub(NON_PROSE, " ")
    body = body.split(/<h[1-6]\b[^>]*>\s*(?:常用命令|实用代码|备忘录)/i, 2).first.to_s if log
    sentences = []
    body.scan(/<(p|li)\b[^>]*>(.*?)<\/\1>/im) do |_tag, html|
      next if html.match?(/<code\b|\A<strong>[^<。！？]+<\/strong>\z|<ul\b|<ol\b/i)

      text = plain_text(html).sub(/\A(?:摘要|主题|说明|简介)[：:]\s*/, "").sub(/\A\d+[、.]\s+/, "")
      next if text.match?(PRIVATE) || text.match?(/备忘录|禁止抄袭|免责声明|如下图|如图所示|原始路径|\bDOI:/i)

      text.split(/(?<=[。！？!?])|(?<=\.)\s+/).each do |sentence|
        sentence = sentence.strip
        next if sentence.size < 10 || sentence == data["title"] || sentence.end_with?("：", ":")
        next if sentence.match?(FRAGMENT) || sentence.match?(DATE_OR_TIME)
        next if log && (!sentence.match?(RESEARCH) || sentence.match?(PERSONAL))
        next if !sentence.match?(/\p{Han}/) && sentence.split.size < 6
        next if sentences.include?(sentence)

        sentence += sentence.match?(/\p{Han}/) ? "。" : "." unless sentence.match?(/[。！？!?.；]\z/)
        if sentences.first && sentences.first.size >= 38 && sentences.first.size + sentence.size > 90
          return sentences.first
        end
        sentences << sentence
        return shorten(sentences.join) if sentences.size == 2 || sentence.size >= 55
      end
      break if sentences.first.to_s.size >= 48
    end
    shorten(sentences.empty? ? subtitle : sentences.join)
  end
end

Jekyll::Hooks.register :posts, :post_convert do |post|
  post.data["digest_text"] = PostDigest.excerpt(post)
end
