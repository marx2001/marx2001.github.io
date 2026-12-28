# frozen_string_literal: true

# Keep data files, notebook outputs and personal paperwork out of the public site.
Jekyll::Hooks.register :site, :post_read do |site|
  site.static_files.reject! do |file|
    path = file.relative_path.delete_prefix("/")
    path.start_with?("img/") && !File.extname(path).downcase.match?(/\A\.(?:png|jpe?g|webp|avif|gif|svg)\z/)
  end
end

# Source files remain untouched. This is a publishing filter, not Git protection.
module BlogPrivacy
  module_function

  CREDENTIAL = /系统密码|(?:密码|口令|密钥|秘钥|(?:\b|_)(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key))["']?\s*[:=：]\s*\S/i
  LOCAL_PATH = %r{\b[A-Za-z]:[\\/]+(1_ML|论文|Users[\\/]+[^\\/"'\r\n]+)[\\/]+([^\s"'\x60<>|，。；]+)}i

  def public_paths(text)
    text.gsub(LOCAL_PATH) do
      root, tail = Regexp.last_match.captures
      prefix = root.downcase.start_with?("users") ? "%USERPROFILE%/" : "./"
      prefix + tail.gsub(/[\\\/]+/, "/")
    end
  end

  def apply(post, text = post.content)
    clean = public_paths(text.lines.reject { |line| CREDENTIAL.match?(line) }.join)
    return if clean == post.content

    post.content = clean
    post.data["excerpt"] = Jekyll::Excerpt.new(post) if post.generate_excerpt?
  end
end

Jekyll::Hooks.register :site, :post_read do |site|
  site.posts.docs.each do |post|
    # CodeLibrary verifies the original checksums before applying the same filter.
    BlogPrivacy.apply(post) unless Jekyll::CodeLibrary.archived?(post)
  end
end
