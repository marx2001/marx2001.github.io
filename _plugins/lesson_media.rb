# frozen_string_literal: true

# Keep duplicate exports out of the site if they are restored from backup.
# Publish just the hand-animated experiments referenced by the player.
Jekyll::Hooks.register :site, :post_read do |site|
  films = %w[s11/band.mp4 s11/lcao.mp4 h04/dft.mp4]
  site.static_files.reject! do |file|
    path = file.relative_path.delete_prefix("/")
    path.start_with?("assets/lessons/") && path.end_with?(".mp4") &&
      !films.include?(path.delete_prefix("assets/lessons/"))
  end
end
