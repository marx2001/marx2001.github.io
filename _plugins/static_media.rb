# frozen_string_literal: true

# Keep data files, notebook outputs and personal paperwork out of the public site.
Jekyll::Hooks.register :site, :post_read do |site|
  site.static_files.reject! do |file|
    path = file.relative_path.delete_prefix("/")
    path.start_with?("img/") && !File.extname(path).downcase.match?(/\A\.(?:png|jpe?g|webp|avif|gif|svg)\z/)
  end
end

# Omit a local installation credential before any list, excerpt or feed is rendered.
Jekyll::Hooks.register :site, :post_read do |site|
  site.posts.docs.each do |post|
    next unless File.basename(post.path) == "2025-12-29-ubuntu上使用pybinding.md"

    post.content = post.content.lines.reject { |line| line.include?("密码") }.join
    post.data["excerpt"] = Jekyll::Excerpt.new(post) if post.generate_excerpt?
  end
end
