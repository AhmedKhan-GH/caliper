#pragma once

namespace dense_cells {
struct RectTarget {
    caliper_gfx::Backend& g;
    caliper_draw::HostTarget host;
    bool ok = false;

    RectTarget(caliper_gfx::Backend& backend, std::uint32_t width, std::uint32_t height) : g(backend) {
        caliper_gfx::TextureDesc d;
        d.width = width;
        d.height = height;
        d.format = caliper_gfx::Format::RGBA8Unorm;
        d.usage = caliper_gfx::kRenderTarget | caliper_gfx::kSampled | caliper_gfx::kCopySrcTex;
        d.label = "parity color";
        host.color = g.create_texture(d);
        d.format = caliper_gfx::Format::RG32Uint;
        d.usage = caliper_gfx::kRenderTarget | caliper_gfx::kCopySrcTex;
        d.label = "parity id";
        host.id = g.create_texture(d);
        d.format = caliper_gfx::Format::Depth32Float;
        d.usage = caliper_gfx::kRenderTarget;
        d.label = "parity depth";
        host.depth = g.create_texture(d);
        host.width = width;
        host.height = height;
        caliper_gfx::TextureDesc c;
        c.width = 256;
        c.height = caliper_gfx::cmap::kBuiltinColormaps;
        c.format = caliper_gfx::Format::RGBA8Unorm;
        c.usage = caliper_gfx::kSampled | caliper_gfx::kCopyDstTex;
        c.label = "parity colormaps";
        host.colormaps = g.create_texture(c);
        std::vector<std::uint32_t> rows(256u * caliper_gfx::cmap::kBuiltinColormaps);
        for (int id = 0; id < caliper_gfx::cmap::kBuiltinColormaps; ++id)
            std::memcpy(rows.data() + 256u * std::uint32_t(id), caliper_gfx::cmap::builtin_lut(id), 256 * 4);
        ok = host.color && host.id && host.depth && host.colormaps && g.write_texture(host.colormaps, rows.data(), 256 * 4);
    }
    ~RectTarget() {
        for (caliper_gfx::Texture t : {host.color, host.id, host.depth, host.colormaps})
            if (t) g.release(t);
    }
    RectTarget(const RectTarget&) = delete;
    RectTarget& operator=(const RectTarget&) = delete;

    bool frame(caliper_draw::DrawRuntime& rt, const caliper_draw::FrameInputs& in,
               std::vector<caliper_gfx::Serial>* serials, std::string* why) {
        caliper_gfx::RenderTarget clear;
        clear.color = host.color;
        clear.id = host.id;
        clear.depth = host.depth;
        clear.clear_rgba = draw_parity::kBackground;
        caliper_gfx::Frame f;
        f.render(caliper_gfx::DrawList(clear));
        const caliper_gfx::Serial s = g.submit(std::move(f));
        if (s == 0) return (*why = "the clear was refused: " + g.last_error(), false);
        serials->push_back(s);
        std::vector<caliper_gfx::Frame> frames;
        if (!rt.encode(&frames, in, host)) {
            const caliper_draw::DrawStatus st = rt.status();
            *why = "the program drew nothing: " + st.error.code + " " + st.error.message;
            return false;
        }
        for (caliper_gfx::Frame& pf : frames) {
            const caliper_gfx::Serial ps = g.submit(std::move(pf));
            if (ps == 0) return (*why = "a frame of the program was refused: " + g.last_error(), false);
            serials->push_back(ps);
        }
        return true;
    }
};

using Document = nlohmann::json;

std::vector<HostTensor> connected_cell() {
    std::vector<int> ni(512*4), ei(8192*2);
    std::vector<float> nf(512*4), ef(8192*2);
    for (unsigned i=0; i<93; ++i) {
        ni[4*i]=i<91 ? 1 : i==91 ? 0 : 3;
        ni[4*i+1]=i<91 ? 3 : i==91 ? -1 : 26;
        ni[4*i+2]=16; ni[4*i+3]=100+i;
        nf[4*i]=1; nf[4*i+1]=93-i;
    }
    for (unsigned i=0; i<91; ++i) {
        ei[4*i]=91; ei[4*i+1]=i;
        ei[4*i+2]=i; ei[4*i+3]=92;
        ef[4*i]=ef[4*i+1]=1;
        ef[4*i+2]=ef[4*i+3]=-0.5f;
    }
    return {HostTensor::of("graph_counts","i32",{4},std::vector<int>{93,182,32,26}),
        HostTensor::of("node_i","i32",{512,4},ni), HostTensor::of("node_f","f32",{512,4},nf),
        HostTensor::of("edge_i","i32",{8192,2},ei), HostTensor::of("edge_f","f32",{8192,2},ef),
        text_tensor(544,"connected ")};
}

struct Image {
    std::vector<std::uint8_t> color, ids;
    std::map<unsigned,std::vector<std::pair<int,int>>> samples;
};

Image render(mr::Metal& metal, const cs::Piece& piece, const std::vector<Published>& data,
             unsigned width, unsigned height, const std::string& name, bool nodes_visible=true, bool selected=true) {
    @autoreleasepool {
        RectTarget target(*metal.backend,width,height);
        REQUIRE(target.ok);
        cd::DrawRuntime runtime(*metal.backend,false);
        cd::Instance instance; instance.program="graph"; instance.panel="graph";
        REQUIRE(runtime.install(piece,instance,mr::kPiecePick).ok());
        for (const auto& r:data) {
            cd::ResourceVersion v;
            v.resource=r.id; v.step=1; v.count=r.count; v.bytes=r.bytes.data(); v.size=r.bytes.size();
            REQUIRE(runtime.set_resource(v).ok());
        }
        Json params=Json::object(); params.set("selected_node",selected ? 10 : -1);
        auto in=frame(piece,params,width); in.viewport[3]=height;
        std::vector<caliper_gfx::Serial> serials;
        std::string why;
        REQUIRE_MESSAGE(target.frame(runtime,in,&serials,&why),why);
        for (const auto serial:serials) REQUIRE(metal.backend->wait(serial));
        Image image;
        image.color=mr::read_back(*metal.backend,target.host.color,width,height);
        image.ids=mr::read_back(*metal.backend,target.host.id,width,height);
        for (unsigned y=0; y<height; ++y) for (unsigned x=0; x<width; ++x) {
            const auto item=mr::identity_of(image.ids,width,x,y);
            if (item) image.samples[unsigned(item-1)].push_back({int(x),int(y)});
        }
        const auto& nodes=resource(data,"nodes");
        const auto out=exporter().out/"dense_cells";
        std::filesystem::create_directories(out);
        REQUIRE(stbi_write_png((out/(name+".png")).string().c_str(),width,height,4,image.color.data(),width*4));
        write(out/(name+".rgba"),image.color.data(),image.color.size());
        write(out/(name+".ids"),image.ids.data(),image.ids.size());
        for (const auto& r:data) if (r.id=="nodes" || r.id=="curves" || r.id=="cells")
            write(out/(name+"-"+r.id+".bin"),r.bytes.data(),r.bytes.size());
        Document report={{"width",width},{"height",height},{"node_count",nodes.count},
            {"visible_ids",image.samples.size()},{"piece_hash",piece.hash}};
        for (const auto& [item,samples]:image.samples) report["samples"][std::to_string(item)]=samples;
        std::ofstream(out/(name+".json"))<<report.dump(2)<<'\n';
        if (nodes_visible) {
            REQUIRE(image.samples.size()==nodes.count);
            for (unsigned i=0; i<nodes.count; ++i) {
                REQUIRE(image.samples.count(i)==1);
                const auto picked=runtime.pick(i);
                REQUIRE(picked);
                CHECK(picked->item==i);
                REQUIRE(picked->fields.size()==6);
                CHECK(picked->fields[0].second==i);
                CHECK(picked->fields[1].second==scalar<unsigned>(nodes,i,20,48));
                CHECK(picked->fields[2].second==scalar<int>(nodes,i,24,48));
                CHECK(picked->fields[3].second==scalar<int>(nodes,i,28,48));
                CHECK(picked->fields[4].second==scalar<int>(nodes,i,32,48));
            }
            const auto hovered=runtime.pick(10);
            REQUIRE(hovered);
            const auto labels=runtime.labels(&*hovered);
            REQUIRE(labels.size()>=2);
            const auto& strings=resource(data,"strings");
            const std::string label(reinterpret_cast<const char*>(strings.bytes.data()+42*64));
            CHECK(labels[labels.size()-1].text==label);
            if (selected) CHECK(labels[labels.size()-2].text==label);
        }
        return image;
    }
}
}

TEST_CASE("Connected Cell Raster Coverage") {
    @autoreleasepool {
        mr::Metal metal;
        if (!metal.backend) CALIPER_SKIP_NO_GPU(metal.why);
        const auto piece=ip::load("attribution_graph");
        const auto data=mr::run_derive(metal.device,piece,dense_cells::connected_cell(),{});
        const auto& nodes=resource(data,"nodes");
        REQUIRE(nodes.count==93);
        REQUIRE(resource(data,"curves").count==182);
        const auto small=dense_cells::render(metal,piece,data,1355,400,"connected-400");
        const auto& cells=resource(data,"cells");
        auto expected_cell_pixel = [&](unsigned i, unsigned width, unsigned height) -> std::pair<int,int> {
            // Exact raster_position() relocation from attribution_graph/1/draw.wgsl:4-38 under identity clip.
            const float px_ndc = scalar<float>(nodes, i, 0, 48);
            const float cx = scalar<float>(cells, i, 0, 40);
            const float cy = scalar<float>(cells, i, 4, 40);
            const float cw = scalar<float>(cells, i, 8, 40);
            const float ch = scalar<float>(cells, i, 20, 40);
            const unsigned rank = scalar<unsigned>(cells, i, 24, 40);
            const unsigned count = scalar<unsigned>(cells, i, 28, 40);
            const unsigned columns = std::min(count, std::max(1u, unsigned(std::ceil(std::sqrt(float(count) * cw / ch)))));
            const float spacing_x = 0.8f * cw / float(columns);
            const float half_w = float(width) * 0.5f, half_h = float(height) * 0.5f;
            const float start_x = ((cx - 0.4f * cw) + 1.0f) * half_w;
            const float start_y = (-(cy + 0.4f * ch) + 1.0f) * half_h;
            const float end_x = ((cx + 0.4f * cw) + 1.0f) * half_w;
            const float end_y = (-(cy - 0.4f * ch) + 1.0f) * half_h;
            const float first_x = std::ceil(start_x - 0.5f);
            const float first_y = std::ceil(start_y - 0.5f);
            const float extent_x = std::floor(end_x - 0.5f) - first_x + 1.0f;
            const float extent_y = std::floor(end_y - 0.5f) - first_y + 1.0f;
            const float cols = std::clamp(std::ceil(std::sqrt(float(count) * extent_x / extent_y)),
                                          std::ceil(float(count) / extent_y), extent_x);
            const float row_count = std::ceil(float(count) / cols);
            const float slot_x = float(rank % unsigned(cols));
            const float slot_y = float(rank / unsigned(cols));
            const float lower_x = first_x + std::floor(slot_x * extent_x / cols);
            const float upper_x = first_x + std::floor((slot_x + 1.0f) * extent_x / cols) - 1.0f;
            const float lower_y = first_y + std::floor(slot_y * extent_y / row_count);
            const float upper_y = first_y + std::floor((slot_y + 1.0f) * extent_y / row_count) - 1.0f;
            const float original_x = cx + (float(rank % columns) + 0.5f - 0.5f * float(columns)) * spacing_x;
            const float relaxation = std::clamp((px_ndc - original_x) / spacing_x, -0.15f, 0.15f);
            const float shift_x = relaxation * (upper_x - lower_x + 1.0f);
            const int sx = int(std::clamp(std::floor((lower_x + upper_x) * 0.5f + 0.5f + shift_x), lower_x, upper_x));
            const int sy = int(std::clamp(std::floor((lower_y + upper_y) * 0.5f + 0.5f), lower_y, upper_y));
            return {sx, sy};
        };
        std::vector<std::pair<int,int>> centers;
        for (unsigned i=0; i<91; ++i) {
            REQUIRE(small.samples.at(i).size()==1);
            const auto [x,y]=small.samples.at(i).front();
            const auto [ex,ey]=expected_cell_pixel(i, 1355, 400);
            CHECK(x==ex); CHECK(y==ey);
            centers.push_back({y,x});
        }
        CHECK(std::is_sorted(centers.begin(),centers.end()));
        const auto taller=dense_cells::render(metal,piece,data,1355,520,"connected-520");
        REQUIRE(taller.samples.size()==93);
        {
            mr::PieceDraw draw(*metal.backend,size);
            set_resources(draw,piece,data);
            Json params=Json::object(); params.set("selected_node",10);
            REQUIRE(draw.draw(frame(piece,params)));
            std::map<unsigned,std::pair<unsigned,unsigned>> samples;
            std::map<unsigned,unsigned> counts;
            for (unsigned y=0; y<size; ++y) for (unsigned x=0; x<size; ++x) {
                const auto item=mr::identity_of(draw.ids,size,x,y);
                if (item) { samples.emplace(unsigned(item-1),std::make_pair(x,y)); ++counts[unsigned(item-1)]; }
            }
            REQUIRE(samples.size()==93);
            Json picks=Json::array();
            bool relocated=false;
            for (unsigned i=0; i<93; ++i) {
                REQUIRE(samples.count(i)==1);
                const auto [x,y]=samples.at(i);
                if (i<91) {
                    CHECK(counts.at(i)==1);
                    const auto original=pixel(scalar<float>(nodes,i,0,48),scalar<float>(nodes,i,4,48));
                    relocated=relocated || int(x)!=original.first || int(y)!=original.second;
                }
                Json row=Json::array(); row.push(x); row.push(y); row.push(std::uint64_t(i));
                picks.push(row);
            }
            CHECK(relocated);
            Export output(size,"connected_cells");
            output.add("graph_dense",piece,data,draw,params,picks);
            output.finish();
        }
        auto edge_piece=piece;
        edge_piece.draw->passes.pop_back();
        edge_piece.hash=cp::piece_hash(edge_piece);
        auto edge_data=data;
        for (auto& r:edge_data) if (r.id=="curves") {
            const auto start=r.bytes.begin()+20*48;
            r.bytes=std::vector<std::uint8_t>(start,start+48); r.count=1;
        }
        const auto edge=dense_cells::render(metal,edge_piece,edge_data,1355,400,"connected-edge",false);
        const auto [x,y]=small.samples.at(10).front();
        const auto p=4*((y+1)*1355+x);
        // Node 10 has one incoming +1.0 edge (pctInput = +1.0), mapping to PRGn #00441b (0, 68, 27).
        CHECK(edge.color[p+1]>edge.color[p]+50);
        CHECK(edge.color[p+1]>edge.color[p+2]+30);
        CHECK(edge.samples.empty());
    }
}
