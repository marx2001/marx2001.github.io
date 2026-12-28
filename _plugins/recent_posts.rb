# frozen_string_literal: true

require "time"
require "cgi"

module BlogText
  def clean_title(title)
    title.to_s.sub(/\A\s*\d{8}\s*[+＋]\s*/, "").strip
  end

  # Recommend real posts outside the current page, preferring the same series.
  def sidebar_posts(posts, slug, page_number)
    data = @context.registers[:site].data
    section = data["sections"][slug]
    selection = data["sidebar"].fetch(slug, {})
    visible = posts.map { |post| post.respond_to?(:url) ? post.url : post["url"] }
    if page_number.to_i == 1 && selection["articles"]&.any?
      picks = selection["articles"]
    else
      series = posts.flat_map { |post| (post["series_nav"] || {})["items"] || [] }
      related = posts.flat_map { |post| post["related"] || [] }
      picks = (series + related).select { |item| item["section"] == section }
      other = data["section_posts"].fetch(section, [])
      first = other.index { |item| visible.include?(item["url"]) } || 0
      picks += other.rotate(first)
    end
    # Curated links may be fewer than the page size. Fill with other
    # articles and prefer distinct titles before recurring diary entries.
    pool = (picks + data["section_posts"].fetch(section, []))
           .reject { |item| visible.include?(item["url"]) }.uniq { |item| item["url"] }
    (pool.uniq { |item| item["title"] } | pool).first(posts.size)
  end

  def reading_minutes(html)
    text = html.to_s.gsub(/<(pre|style|script)\b[^>]*>.*?<\/\1>/im, " ")
    text = CGI.unescapeHTML(text.gsub(/<[^>]+>/, " "))
    characters = text.scan(/\p{Han}/).length
    words = text.scan(/[a-zA-Z0-9]+/).length
    [(characters / 350.0 + words / 200.0).ceil, 1].max
  end
end

Liquid::Template.register_filter(BlogText)

module Jekyll
  class Notebook < Generator
    include BlogText
    priority :highest

    # Legacy labels belong to metadata.
    LABEL = /[（(](原创自研|研究笔记|研究方案|原创脚本|改编脚本|绘图教程|建模流程|文献整理|原创教程|原创脚本与流程)[）)]/

    def generate(site)
      posts = site.posts.docs.sort_by { |post| [post.date, post.url] }.reverse
      by_slug = {}
      destinations = {}
      topics = site.data.fetch("topics")
      posts.each do |post|
        data = post.data
        data["title"] = clean_title(data["title"])
        data["categories"] = Array(data["categories"]).map { |name| name.to_s.strip.downcase }
        if data["categories"].empty? || (data["categories"] - site.data["sections"].keys).any?
          raise Errors::FatalException, "#{post.relative_path} 栏目错误，请从 #{site.data['sections'].keys.join(', ')} 中选择"
        end
        if data["categories"].first == "sci-note"
          title = data["title"]
          data["title"] = title.sub(/\A(?:#{LABEL}\s*)+/, "").sub(/\s*#{LABEL}\z/, "").strip
          data["script_note"] = true if title.include?("脚本") && title != data["title"]
        end
        raise Errors::FatalException, "#{post.relative_path} 缺少标题" if data["title"].empty?

        path = CGI.unescape(post.url).downcase.sub(/(?:\/index\.html|\.html|\/)\z/, "")
        if destinations.key?(path)
          raise Errors::FatalException, "文章链接重复 #{post.relative_path} 和 #{destinations[path]}，请检查 permalink"
        end
        destinations[path] = post.relative_path
        slug = File.basename(post.url)
        if by_slug.key?(slug)
          Jekyll.logger.warn "链接末段重复，置顶和系列可能混淆", "#{slug} (#{post.relative_path})"
        end
        by_slug[slug] = post
        if data["last_modified_at"] && Time.parse(data["last_modified_at"].to_s).to_date < post.date.to_date
          data.delete("last_modified_at")
        end
        section = site.data["sections"][data["categories"].first]
        data["section"] = section
        # Both copied templates and the local post wizard use this default.
        category = data["categories"].first
        if data["background"].nil? || data["background"] == "auto"
          data["background"] = if %w[learning writing].include?(category)
                                 "/assets/covers/#{category}.webp"
                               else
                                 "/img/bg-#{category}.jpg"
                               end
        end
        data["tags"] = (Array(data["tags"]) + [section]).compact.uniq
      end

      site.data["sidebar"].each_value do |config|
        config["articles"] = config.fetch("picks").filter_map do |slug|
          entry = by_slug[slug.to_s]
          summary(entry) if entry
        end
      end

      topics.each do |id, topic|
        pattern = Regexp.new(topic["match"], Regexp::IGNORECASE)
        start = topic["start"].filter_map { |slug| by_slug[slug.to_s] }
        matching = posts.select do |post|
          post.data["categories"].intersect?(%w[sci-note learning reading]) &&
            (pattern.match?(post.data["title"]) || (id == "automation" && post.data["script_note"]))
        end
        articles = start | matching
        articles.each { |post| post.data["tags"] |= [topic["name"]] }
        topic["articles"] = articles.map { |post| summary(post) }
        topic["intro_count"] = start.length
        page = PageWithoutAFile.new(site, site.source, "topics/#{id}", "index.html")
        page.data.merge!("layout" => "topic", "title" => topic["name"],
                         "description" => topic["description"], "topic" => id)
        site.pages << page
      end

      site.data["series"].each do |series|
        entries = series["slugs"].filter_map { |slug| by_slug[slug] }
        items = entries.map { |entry| summary(entry) }
        entries.each_with_index do |post, index|
          post.data["series_nav"] = { "name" => series["name"], "items" => items, "index" => index }
        end
      end

      posts.each do |post|
        series = post.data.dig("series_nav", "items") || []
        excluded = series.map { |item| item["url"] } << post.url
        related = posts.select do |candidate|
          !excluded.include?(candidate.url) && post.data["tags"].intersect?(candidate.data["tags"])
        end
        ranked = related.sort_by do |other|
          shared = post.data["tags"] & other.data["tags"]
          [-shared.length, (post.date - other.date).abs]
        end
        post.data["related"] = ranked.first(3).map { |item| summary(item) }
      end

      # Resolve pins before pagination so they also lead their own category.
      pins = Array(site.config["pinned_posts"]).map(&:to_s).uniq
      posts.each do |post|
        position = pins.index(File.basename(post.url))
        post.data["pinned"] = !position.nil? || post.data["pinned"] == true
        post.data["pin_priority"] = position ? pins.size - position : 0
      end
      recent = posts.sort_by do |post|
        [post.data["pinned"] ? 1 : 0, post.data["pin_priority"],
         Time.parse((post.data["last_modified_at"] || post.date).to_s), post.date, post.url]
      end.reverse
      # Use the homepage order before pagination, including its date and URL tie-breaks.
      recent.each_with_index { |post, index| post.data["recent_rank"] = recent.length - index }
      site.data["recent_posts"] = recent
      site.data["section_posts"] = recent.map { |post| summary(post) }.group_by { |item| item["section"] }
    end

    private

    def summary(post)
      { "title" => post.data["title"], "url" => post.url,
        "date" => post.date.strftime("%Y-%m-%d"), "section" => post.data["section"] }
    end
  end
end
