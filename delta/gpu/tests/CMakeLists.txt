# Machine-enforced layering (a scaled-down Chromium DEPS check): directory
# dependency rules + the module's public include surface.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  add_test(NAME gpu_layering
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_layering.py
            ${CMAKE_SOURCE_DIR})
endif()

add_delta_test(gcn_detile_test
  SOURCES
    gcn_detile_test.cc
    ../gcn/gcn_detile.cc
  DEPS delta_deps)

add_delta_test(gcn_decode_test
  SOURCES
    gcn_decode_test.cc
    ../gcn/gcn_decode.cc
    ../guest_page_table.cc
  DEPS delta_deps)

add_delta_test(rdna_decode_test
  SOURCES
    rdna_decode_test.cc
    ../ps5/rdna/rdna_decode.cc
    ../gcn/gcn_decode.cc
    ../guest_page_table.cc
  DEPS delta_deps)

add_delta_test(gcn_disasm_test
  SOURCES
    gcn_disasm_test.cc
    ../gcn/gcn_disasm.cc
    ../gcn/gcn_decode.cc
    ../guest_page_table.cc
  DEPS delta_deps)

add_delta_test(gcn_audit_test
  SOURCES
    gcn_audit_test.cc
    ../gcn/gcn_audit.cc
    ../gcn/gcn_disasm.cc
    ../gcn/gcn_decode.cc
    ../guest_page_table.cc
  DEPS delta_deps)

add_delta_test(pm4_test
  SOURCES pm4_test.cc
  DEPS delta_deps)

add_delta_test(agc_queue_test
  SOURCES
    agc_queue_test.cc
    ../ps5/cmd_processor.cc
    ../ps5/cmd_trace.cc
    ../gpu_perf.cc
    ../ps5/reg_state.cc
    ../ps5/label_publisher.cc
    ../ps5/rdna/rdna_decode.cc
    ../gcn/gcn_detile.cc
    ../guest_page_table.cc
    ../render/compute/gds_dma.cc
  DEPS delta_deps)

add_delta_test(guest_memory_ranges_test
  SOURCES guest_memory_ranges_test.cc ../ps5/guest_memory_ranges.cc
    ../render/memory/host_mappings.cc
  DEPS delta_deps)

add_delta_test(agc_label_publish_test
  SOURCES agc_label_publish_test.cc ../ps5/label_publisher.cc
  DEPS delta_deps)

add_delta_test(gcn_spirv_test
  SOURCES gcn_spirv_test.cc
  DEPS delta_gpu)
add_delta_test(gcn_isa_coverage_test
  SOURCES gcn_isa_coverage_test.cc
  DEPS delta_gpu)
add_delta_test(spv_opt_test
  SOURCES spv_opt_test.cc
  DEPS delta_gpu)
target_link_libraries(spv_opt_test PRIVATE spirv_headers_iface)
add_delta_test(rdna_compute_image_test
  SOURCES rdna_compute_image_test.cc
  DEPS delta_gpu)
add_delta_test(rdna_global_test
  SOURCES rdna_global_test.cc
  DEPS delta_gpu)
add_delta_test(rdna_bvh_test
  SOURCES rdna_bvh_test.cc
  DEPS delta_gpu)
add_delta_test(render_draw_test
  SOURCES render_draw_test.cc
  DEPS delta_gpu)
target_link_libraries(render_draw_test PRIVATE spirv_headers_iface)
# This suite checks staged bindings; direct reads have separate native fixtures.
set_tests_properties(render_draw_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

add_delta_test(gcn_exec_mimg_test
  SOURCES gcn_exec_mimg_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_mimg_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

# 3D image stores and atomics in pixel shaders (needs a Vulkan device).
add_delta_test(gcn_exec_img3d_test
  SOURCES gcn_exec_img3d_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_img3d_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

# VALU semantics on the GPU against CPU references (needs a Vulkan device).
add_delta_test(gcn_exec_valu_test
  SOURCES gcn_exec_valu_test.cc
  DEPS delta_gpu)
target_link_libraries(gcn_exec_valu_test PRIVATE spirv_headers_iface)
set_tests_properties(gcn_exec_valu_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

add_delta_test(render_mirror_binding_test
  SOURCES render_mirror_binding_test.cc
  DEPS delta_gpu)
target_link_libraries(render_mirror_binding_test PRIVATE spirv_headers_iface)
set_tests_properties(render_mirror_binding_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT_GCN=1")

add_delta_test(render_guest_direct_test
  SOURCES render_guest_direct_test.cc
  DEPS delta_gpu)
set_tests_properties(render_guest_direct_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT_GCN=1")

add_delta_test(render_placement_test
  SOURCES render_placement_test.cc
  DEPS delta_gpu)
set_tests_properties(render_placement_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_MEMORY_MODEL=discrete")

add_delta_test(vk_memory_span_test
  SOURCES
    vk_memory_span_test.cc
    ../vulkan/vk_memory_span.cc
  DEPS delta_deps)

add_delta_test(render_color_mask_test
  SOURCES render_color_mask_test.cc
  DEPS delta_gpu)

add_delta_test(bc6_texture_test
  SOURCES bc6_texture_test.cc
  DEPS delta_gpu)

add_delta_test(render_compute_hazard_test
  SOURCES
    render_compute_hazard_test.cc
  DEPS delta_deps)

add_delta_test(render_index_upload_test
  SOURCES
    render_index_upload_test.cc
    ../render/draw/index_upload.cc
  DEPS delta_deps)

# Needs a GPU: every backend without a usable device is skipped.
add_delta_test(rhi_conformance_test
  SOURCES rhi_conformance_test.cc
  DEPS delta_gpu)
target_link_libraries(rhi_conformance_test PRIVATE spirv_headers_iface)

# Developer benchmark: GPU index conversion for sparse and dense draws.
add_executable(index_convert_bench index_convert_bench.cc)
target_link_libraries(index_convert_bench PRIVATE delta_gpu)

# Developer tool (not a test): lowers the recompiler's SPIR-V cache through the
# OpenGL backend's GLSL path and compiles it with the driver.
if(DELTA_GPU_OPENGL)
  add_executable(rhi_lowering_corpus rhi_lowering_corpus.cc)
  target_link_libraries(rhi_lowering_corpus PRIVATE delta_gpu spirv-cross-glsl
                        ${EPOXY_LIBRARY} OpenGL::EGL OpenGL::OpenGL)
  target_include_directories(rhi_lowering_corpus PRIVATE ${EPOXY_INCLUDE_DIR})
endif()

# Developer tool, not a test: the D3D12 backend's shader path over the
# recompiler's SPIR-V cache (see the file header for usage).
if(DELTA_HAVE_D3D12)
  add_executable(rhi_hlsl_corpus rhi_hlsl_corpus.cc)
  target_link_libraries(rhi_hlsl_corpus PRIVATE delta_gpu spirv-cross-core)
  if(NOT WIN32)
    target_include_directories(rhi_hlsl_corpus PRIVATE ${VKD3D_INCLUDE_DIRS})
  endif()
endif()

add_delta_test(gcn_exec_scalar_test
  SOURCES gcn_exec_scalar_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_scalar_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

add_delta_test(gcn_exec_mem_test
  SOURCES gcn_exec_mem_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_mem_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

add_delta_test(gcn_exec_flat_cs_test
  SOURCES gcn_exec_flat_cs_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_flat_cs_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

add_delta_test(gcn_exec_flat_gfx_test
  SOURCES gcn_exec_flat_gfx_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_flat_gfx_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")

# Neo SDWA / DPP and the LDS_DIRECT operand on the GPU against CPU references.
add_delta_test(gcn_exec_sdwa_dpp_test
  SOURCES gcn_exec_sdwa_dpp_test.cc
  DEPS delta_gpu)
set_tests_properties(gcn_exec_sdwa_dpp_test PROPERTIES
  ENVIRONMENT "SDL_VIDEODRIVER=offscreen;DELTA_GPU_NOPRESENT=1;DELTA_GPU_SNAPEVERY=1000000;DELTA_GPU_SNAPEVERY_MAX=0;DELTA_GPU_ASYNC_PIPELINES=0;DELTA_GPU_DIRECT=0")
