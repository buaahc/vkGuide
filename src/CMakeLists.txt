
# Add source to this project's executable.
add_executable (vkRenderer 
  main.cpp
  vk_engine.cpp
  vk_engine.h
  vk_loader.cpp
  vk_loader.h
 )

 set_property(TARGET vkRenderer PROPERTY CXX_STANDARD 20)
set_property(TARGET vkRenderer PROPERTY VS_DEBUGGER_WORKING_DIRECTORY $<TARGET_FILE_DIR:vkRenderer>)

target_include_directories(vkRenderer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(vkRenderer PUBLIC "${CMAKE_SOURCE_DIR}/third_party/imgui")
target_include_directories(vkRenderer PUBLIC "${CMAKE_SOURCE_DIR}/third_party/fastgltf/include")


target_link_libraries(vkRenderer vkguide_shared  vkbootstrap)
target_link_libraries(vkRenderer vkguide_shared  imgui)
target_link_libraries(vkRenderer vkguide_shared  fastgltf)

add_custom_command(TARGET vkRenderer POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_RUNTIME_DLLS:vkRenderer> $<TARGET_FILE_DIR:vkRenderer>
  COMMAND_EXPAND_LISTS
  )
